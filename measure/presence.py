"""Присутствие страны в окне: можно ли считать «первым появлением» то, что видно в данных (PIPELINE, шаг 1б).

    python -m measure.presence      # пересобрать derived/presence.parquet из coverage.parquet и манифеста

Явление «появилось» в стране, если просмотров ≥ порога, а предыдущие W дней их не было (протокол
0001, §5). Но «не было» верно только тогда, когда страна в эти дни **наблюдалась**. Если страна
вернулась после отсутствия (Нидерланды: нет с 11.2023, снова в 2026) или источник пропустил
день, каждая её страница через W тихих дней дала бы «событие» — тысячи ложных переходов за один
день (ревью 08.12.2026, §3). Здесь определено, когда страна присутствует, и в какие дни событиям
можно доверять.

Страна присутствует в день (`present`), если одновременно: день загружен (иначе причина
`missing_remote` — состояние, не ноль, TM-5); день не раньше `not_before[страна]` (США — 20.09.2023,
до этого другой малый набор; причина `before_full_set`); строк не меньше `min_rows` (иначе
`few_rows` — единичные строки это шум приватности); минимальный просмотр не выше `max_floor`
(иначе `high_min_views` — опубликован набор с повышенным порогом). Порог 90 — «обычный» для стран
протокола; `max_floor = 100`, а не 90: шум приватности сдвигает порог на единицы, и по строгому
правилу день мигал бы.

Чистые функции работают с таблицей покрытия (`collect.coverage.build`) и множеством загруженных
дней; запись файла — только в `main`.

@invariant: первые `window` дней наблюдения не порождают событий — для них окно неполное
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

#: Причины, по которым страна не присутствует; порядок — приоритет проверки.
REASONS = ("ok", "missing_remote", "before_full_set", "few_rows", "high_min_views")


@dataclass(frozen=True)
class PresenceRules:
    """Что считается «страна опубликована в этот день»."""

    #: Меньше строк в день — единичный шум приватности, а не публикация.
    min_rows: int = 100
    #: Минимальный просмотр в дне не выше этого — иначе другой набор с повышенным порогом.
    max_floor: int = 100
    #: Первый день полноценной публикации страны (США: до 20.09.2023 — малый набор, баг источника).
    not_before: Mapping[str, date] = field(default_factory=lambda: {"US": date(2023, 9, 20)})


def presence_table(
    cov: pd.DataFrame,
    ok_days: Collection[date],
    first: date,
    last: date,
    rules: PresenceRules | None = None,
) -> pd.DataFrame:
    """Длинная таблица `day, country_code, present, reason` на каждый день календаря и страну."""
    rules = rules or PresenceRules()
    calendar = pd.date_range(first, last, freq="D", name="day")
    countries = sorted(cov["country_code"].unique())
    grid = pd.MultiIndex.from_product(
        [calendar, countries], names=["day", "country_code"]
    ).to_frame(index=False)
    seen = cov[["day", "country_code", "rows", "min_views"]]
    t = grid.merge(seen, on=["day", "country_code"], how="left")
    t["rows"] = t["rows"].fillna(0)

    loaded = t["day"].dt.date.isin(set(ok_days))
    early = pd.Series(False, index=t.index)
    for cc, start in rules.not_before.items():
        early |= (t["country_code"] == cc) & (t["day"] < pd.Timestamp(start))

    reason = pd.Series("ok", index=t.index, dtype="object")
    # Проверки идут от менее приоритетной к более: последняя запись побеждает.
    reason[t["min_views"] > rules.max_floor] = "high_min_views"
    reason[t["rows"] < rules.min_rows] = "few_rows"
    reason[early] = "before_full_set"
    reason[~loaded] = "missing_remote"
    t["reason"] = reason
    t["present"] = t["reason"] == "ok"
    return t[["day", "country_code", "present", "reason"]]


def presence_by_day(
    cov: pd.DataFrame,
    ok_days: Collection[date],
    first: date,
    last: date,
    rules: PresenceRules | None = None,
) -> pd.DataFrame:
    """Календарь `first … last` × страны → «страна присутствовала в этот день» (булева матрица)."""
    long = presence_table(cov, ok_days, first, last, rules)
    return long.pivot(index="day", columns="country_code", values="present").astype(bool)


def eligible_event_days(presence: pd.DataFrame, window: int, max_missing: int = 0) -> pd.DataFrame:
    """День d годится для событий страны, только если она присутствовала в днях окна перед ним.

    Окно — [d − window, d − 1], сам день d не входит. По умолчанию (`max_missing = 0`, правило
    ревью §3) нужны **все** дни окна. `max_missing = k` терпит до k отсутствующих дней: одиночная
    дыра (восстановленный день с порогом 450, пропуск источника) тогда не отключает страну на
    `window` дней, а длинное отсутствие (Нидерланды) всё равно отключает — в окне после возвращения
    набирается больше k дыр. Допуск — параметр протокола (решение владельца, §14.2), не код.

    Первые `window` дней календаря всегда негодны: окно неполное, «первое появление» там
    неотличимо от начала наблюдений.
    """
    if window < 1:
        raise ValueError("окно — не меньше одного дня")
    if not 0 <= max_missing < window:
        raise ValueError("допуск дыр — от нуля до window − 1")
    previous = presence.shift(1, fill_value=False).astype(int)
    seen = previous.rolling(window, min_periods=window).sum()
    return (seen >= window - max_missing).fillna(False).astype(bool)


def present_in_window(presence: pd.DataFrame, country: str, day: date, window: int) -> bool:
    """Одиночный вопрос: наблюдалась ли страна во всех днях окна перед `day`."""
    ts = pd.Timestamp(day)
    if country not in presence.columns or ts not in presence.index:
        return False
    return bool(eligible_event_days(presence, window).at[ts, country])


def segments(presence: pd.Series) -> list[tuple[date, date, int]]:
    """Непрерывные отрезки присутствия страны: (первый день, последний день, дней)."""
    out: list[tuple[date, date, int]] = []
    start = prev = None
    for ts, ok in presence.items():
        if ok and start is None:
            start = ts
        if not ok and start is not None:
            out.append((start.date(), prev.date(), (prev - start).days + 1))
            start = None
        prev = ts
    if start is not None:
        out.append((start.date(), prev.date(), (prev - start).days + 1))
    return out


def eligible_share(
    presence: pd.DataFrame,
    window: int,
    tolerances: tuple[int, ...],
    first: date,
    last: date,
) -> pd.DataFrame:
    """Доля дней периода, годных для событий, по странам и допускам дыр (цена правила окна)."""
    span = presence.loc[pd.Timestamp(first) : pd.Timestamp(last)]
    cols = {}
    for k in tolerances:
        ok = eligible_event_days(presence, window, max_missing=k).loc[span.index]
        cols[f"допуск_{k}"] = ok.mean().round(3)
    return pd.DataFrame(cols)


def report(table: pd.DataFrame, countries: tuple[str, ...], window: int = 28) -> str:
    """Текст для ревью: отрезки присутствия, причины отсутствия и цена правила окна."""
    wide = table.pivot(index="day", columns="country_code", values="present").astype(bool)
    lines = ["Отрезки присутствия (по правилам PresenceRules):"]
    for cc in countries:
        segs = segments(wide[cc])
        lines.append(f"  {cc}: " + "; ".join(f"{a}…{b} ({n} дн.)" for a, b, n in segs if n >= 3))
    gone = table[(~table["present"]) & table["country_code"].isin(countries)]
    reasons = gone.groupby(["country_code", "reason"]).size().unstack(fill_value=0)
    lines += ["", "Дней без присутствия по причинам:", reasons.reindex(list(countries)).to_string()]
    days = sorted(table["day"].unique())
    train_end = pd.Timestamp("2024-12-31")
    share = {
        "обучение 06.02.2023–31.12.2024": eligible_share(
            wide, window, (0, 3, 7), days[0].date(), train_end.date()
        ),
        "проверка 01.01–30.06.2025": eligible_share(
            wide, window, (0, 3, 7), date(2025, 1, 1), date(2025, 6, 30)
        ),
    }
    for name, df in share.items():
        lines += [
            "",
            f"Доля дней, годных для событий (окно {window}), {name}:",
            df.reindex(list(countries)).to_string(),
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Пересобрать `derived/presence.parquet` по загруженным дням (читает coverage.parquet)."""
    import sys

    show = bool(argv and "--report" in argv)

    from collect import coverage as cv
    from collect import wikimedia as wm
    from collect.config import Settings

    data_dir = Settings.load().data_dir
    manifest = wm.read_manifest(data_dir)
    days = sorted(date.fromisoformat(d) for d in manifest)
    ok_days = {date.fromisoformat(d) for d, r in manifest.items() if r.status == "ok"}
    cov = pd.read_parquet(cv.coverage_path(data_dir))
    table = presence_table(cov, ok_days, days[0], days[-1])
    out = data_dir / "derived" / "presence.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".tmp")
    table.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(out)
    shares = table["reason"].value_counts(normalize=True).round(3).to_dict()
    sys.stdout.write(f"записано {out} ({len(table)} строк); доли причин: {shares}\n")
    if show:
        sys.stdout.write(report(table, ("NL", "BE", "DE", "GB", "US", "FR", "PL", "UA")) + "\n")
    return 0


if __name__ == "__main__":
    import sys as _sys

    raise SystemExit(main(_sys.argv[1:]))
