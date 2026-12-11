"""События и эпизоды по странам охвата — общая таблица для всех измерителей (ADR-0007 П1; концепция §2).

    python -m world.events             # все пороги, все месяцы окна, по порядку

**Событие** — правила протокола 0001 ред. 3 (`measure.events.find_events`): просмотры ≥ θ, 28 дней тишины
перед ним, страна присутствовала в окне (допуск 7 дней отсутствия), подтверждение S1 (ещё день ≥ θ из двух
следующих), общее событие — один QID в ≥ 2 странах в один день.

**Эпизод** — новое явление (протокол 0002): событие открывает эпизод, если в предыдущие 180 дней у QID не
было ни одного дня ≥ θ ни в одной стране охвата (`prev_seen_day` — последний такой день). Первые 180 дней
окна эпизодов не открывают: тишину нечем проверить. Остальные события явления относятся к последнему
открытому эпизоду (`episode_start`); события до первого эпизода — без эпизода.

**Пропуски не скрываются** (TM-5): `silence_missing_max` — наибольшее по полностью видимым странам число
дней отсутствия в 180 днях перед событием. Допуск — параметр протокола (в 0002 — 7 дней), не этого модуля.

Результат — `derived/world/events/theta=<θ>/month=YYYY-MM.parquet`: поля `measure.events` плюс
`prev_seen_day, new_phenomenon, episode_start, silence_missing_max`.

@invariant: месяцы идут по порядку; «последний день ≥ θ» и «текущий эпизод» переносятся между месяцами
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from collect.config import read_env
from identity import qid as qid_mod
from measure import events as mev
from measure import presence as pr
from world import panel as wpanel
from world import scope

EPISODE_SILENCE = 180
EPISODES_FROM = scope.WINDOW_FIRST + timedelta(days=EPISODE_SILENCE)


def events_path(data_dir: Path, theta: int, month: str) -> Path:
    return scope.world_dir(data_dir) / "events" / f"theta={theta}" / f"month={month}.parquet"


def load_panel_range(data_dir: Path, start: date, end: date) -> pd.DataFrame:
    """Строки панели охвата за [start, end]; qid — целое без «Q»."""
    frames = []
    for month in qid_mod.months_between(start.strftime("%Y-%m"), end.strftime("%Y-%m")):
        path = wpanel.panel_path(data_dir, month)
        if path.is_file():
            df = pd.read_parquet(path, columns=["day", "country_code", "qid", "views"])
            frames.append(df[(df["day"] >= pd.Timestamp(start)) & (df["day"] <= pd.Timestamp(end))])
    if not frames:
        return pd.DataFrame(columns=["day", "country_code", "qid", "views"])
    rows = pd.concat(frames, ignore_index=True)
    rows["qid"] = rows["qid"].str.slice(1).astype("int64")
    rows["views"] = rows["views"].astype("int64")
    return rows


def presence_wide(data_dir: Path, countries: tuple[str, ...]) -> pd.DataFrame:
    table = pd.read_parquet(
        data_dir / "derived" / "presence.parquet",
        filters=[("day", "<=", pd.Timestamp(scope.WINDOW_LAST))],
    )
    table = table[table["country_code"].isin(countries)]
    return (
        table.pivot(index="day", columns="country_code", values="present")
        .fillna(False)
        .astype(bool)
    )


def silence_missing(present_full: pd.DataFrame, window: int = EPISODE_SILENCE) -> pd.Series:
    """Для каждого дня — наибольшее по странам число дней отсутствия в `window` днях перед ним."""
    absent = (~present_full).astype(int).shift(1, fill_value=0)
    return absent.rolling(window, min_periods=1).sum().max(axis=1).astype(int)


def _lookup(keys: pd.Series, state: pd.Series, like: pd.Series) -> pd.Series:
    """День из состояния (qid → день) по ключам; где нет — NaT того же типа, что `like`."""
    empty = pd.Series(pd.NaT, index=keys.index, dtype=like.dtype)
    if state.empty:
        return empty
    found = keys.map(state)
    return empty.where(found.isna(), found.astype(like.dtype))


def label_month(
    events: pd.DataFrame,
    seen: pd.DataFrame,
    last_seen: pd.Series,
    current_start: pd.Series,
    episodes_from: date = EPISODES_FROM,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Пометить события месяца: последний день ≥ θ до события, новое явление, начало эпизода.

    `seen` — пары (qid, day) месяца с просмотрами ≥ θ хоть в одной стране охвата; `last_seen` и
    `current_start` — состояние на конец предыдущего месяца (qid → день). `episodes_from` — с какого дня
    эпизоды открываются (у другого источника — своё окно). Возвращает события и новое состояние.
    """
    s = seen[["qid", "day"]].drop_duplicates().sort_values(["qid", "day"], ignore_index=True)
    s["prev_seen_day"] = s.groupby("qid")["day"].shift(1)
    s["prev_seen_day"] = s["prev_seen_day"].fillna(_lookup(s["qid"], last_seen, s["day"]))
    out = events.merge(s, on=["qid", "day"], how="left")
    gap = (out["day"] - out["prev_seen_day"]).dt.days
    out["new_phenomenon"] = (out["day"] >= pd.Timestamp(episodes_from)) & (
        out["prev_seen_day"].isna() | (gap > EPISODE_SILENCE)
    )
    out = out.sort_values(["qid", "day", "country_code"], ignore_index=True)
    start = out["day"].where(out["new_phenomenon"])
    out["episode_start"] = start.groupby(out["qid"]).ffill()
    out["episode_start"] = out["episode_start"].fillna(
        _lookup(out["qid"], current_start, out["day"])
    )
    new_last = s.groupby("qid")["day"].max()
    new_start = out.loc[out["new_phenomenon"]].groupby("qid")["day"].max()
    return out, new_last.combine_first(last_seen), new_start.combine_first(current_start)


def build_all(data_dir: Path, thetas: tuple[int, ...] = scope.THETAS) -> dict[int, int]:
    countries = scope.countries(data_dir)
    full = scope.countries(data_dir, ("full",))
    present = presence_wide(data_dir, countries)
    eligible = pr.eligible_event_days(present, mev.WINDOW, max_missing=mev.MAX_MISSING)
    missing = silence_missing(present[list(full)])
    missing.index = pd.DatetimeIndex(missing.index).astype("datetime64[ns]")
    state = {
        t: (pd.Series(dtype="datetime64[ns]"), pd.Series(dtype="datetime64[ns]")) for t in thetas
    }
    totals = dict.fromkeys(thetas, 0)
    for month in scope.months():
        first, last = wpanel.month_bounds(month)
        rows = load_panel_range(
            data_dir, first - timedelta(days=mev.WINDOW), last + timedelta(days=mev.CONFIRM_DAYS)
        )
        rows["day"] = rows["day"].astype("datetime64[ns]")
        in_month = (rows["day"] >= pd.Timestamp(first)) & (rows["day"] <= pd.Timestamp(last))
        for theta in thetas:
            found = mev.find_events(rows, theta, eligible)
            found = found[
                (found["day"] >= pd.Timestamp(first)) & (found["day"] <= pd.Timestamp(last))
            ]
            found = mev.add_common_flags(found)
            seen = rows.loc[in_month & (rows["views"] >= theta), ["qid", "day"]]
            labelled, last_seen, current = label_month(found, seen, *state[theta])
            state[theta] = (last_seen, current)
            labelled["silence_missing_max"] = labelled["day"].map(missing).astype("Int16")
            labelled["qid"] = "Q" + labelled["qid"].astype(str)
            qid_mod.write_atomic(labelled, events_path(data_dir, theta, month))
            totals[theta] += len(labelled)
        sys.stdout.write(f"{month}: " + ", ".join(f"θ{t} {totals[t]}" for t in thetas) + "\n")
        sys.stdout.flush()
    return totals


def load_events(data_dir: Path, theta: int, columns: list[str] | None = None) -> pd.DataFrame:
    files = sorted(
        (scope.world_dir(data_dir) / "events" / f"theta={theta}").glob("month=*.parquet")
    )
    if not files:
        return pd.DataFrame(columns=columns or [])
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="События и эпизоды по странам охвата")
    ap.add_argument("--thetas", default=",".join(map(str, scope.THETAS)))
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    build_all(data_dir, tuple(int(t) for t in args.thetas.split(",")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
