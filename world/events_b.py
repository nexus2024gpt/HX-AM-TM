"""События источника B (top-per-country) по правилам A — для сопоставимости (протокол 0004) и проверки К13 (протокол 0006).

    python -m world.events_b                       # открытое окно B: 06.02.2023 – 08.01.2025 (пересечение с A)

**Панель B** — по дням: страна × явление → просмотры (`views_ceil`, округлены вверх до 100; одно явление в разных
разделах страны — сумма). Название статьи → QID — `identity.titles` (`derived/titles/qid_map.parquet`); без QID —
строка не входит (считается отдельно). **Присутствие** страны в день — есть хоть одна её строка в снимке B (у B
страна без ответа — пропуск, не ноль; TM-5).

**Событие** — те же правила, что у A (`measure.events.find_events`: 28 дней тишины, присутствие в окне с допуском 7
дней, подтверждение S1 — ещё день в списке из двух следующих; общее событие — ≥ 2 стран в день). **Порога нет**:
в B есть только верх списка страны — за 01.03.2024 около 190 статей на страну, наименьшие просмотры 1 100–4 500
(медиана 1 200; замер 11.12.2026), поэтому «событие B» — попадание в список. **Эпизод** — новое явление,
`world.events.label_month` с началом эпизодов через 180 дней после начала окна.

**Замки.** Каждый день читается через `lock.registry.check_read`: дни под `bc-2021-2022`, `bc-2026-06` и резервом
без открытого замка — отказ. По умолчанию — только открытое окно.

Результат — `derived/world_b/events/month=YYYY-MM.parquet` (поля как у `world.events`, без порога в пути).

@invariant: читает B только через проверку замка; месяцы идут по порядку
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from collect import wikimedia_top as wt
from collect.config import read_env
from identity import qid as qid_mod
from lock.registry import SOURCE_B, check_range
from measure import events as mev
from measure import presence as pr
from world import events as wev
from world import scope

OPEN_FIRST, OPEN_LAST = date(2023, 2, 6), date(2025, 1, 8)
#: Порог для `find_events`: любая строка списка B уже выше пола страны (1 100+ просмотров).
THETA_ANY = 1


def events_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "world_b" / "events"


def qid_lookup(data_dir: Path) -> pd.DataFrame:
    q = pd.read_parquet(
        data_dir / "derived" / "titles" / "qid_map.parquet", columns=["project", "article", "qid"]
    )
    return q.dropna(subset=["qid"])


def panel_day(
    data_dir: Path, day: date, lookup: pd.DataFrame, countries: tuple[str, ...]
) -> pd.DataFrame:
    """(day, country_code, qid — целое без «Q», views) за день; пустая таблица — снимка нет."""
    path = wt.snapshot_path(data_dir, day)
    if not path.is_file():
        return pd.DataFrame(columns=["day", "country_code", "qid", "views"])
    snap = pd.read_parquet(path, columns=["country_code", "project", "article", "views_ceil"])
    snap = snap[snap["country_code"].isin(countries)].merge(lookup, on=["project", "article"])
    out = snap.groupby(["country_code", "qid"], as_index=False)["views_ceil"].sum()
    out = out.rename(columns={"views_ceil": "views"})
    out["day"] = pd.Timestamp(day)
    out["qid"] = out["qid"].str.slice(1).astype("int64")
    return out[["day", "country_code", "qid", "views"]]


def presence(panel: pd.DataFrame, days: list[date], countries: tuple[str, ...]) -> pd.DataFrame:
    """День × страна: есть ли у страны хоть одна строка в B."""
    have = panel.groupby(["day", "country_code"]).size().unstack(fill_value=0) > 0
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in days], name="day")
    return have.reindex(index=index, columns=list(countries), fill_value=False)


def build(data_dir: Path, first: date = OPEN_FIRST, last: date = OPEN_LAST) -> int:
    check_range(data_dir, SOURCE_B, first, last)
    countries = scope.countries(data_dir, ("full",))
    lookup = qid_lookup(data_dir)
    days = [first + timedelta(n) for n in range((last - first).days + 1)]
    panel = pd.concat([panel_day(data_dir, d, lookup, countries) for d in days], ignore_index=True)
    present = presence(panel, days, countries)
    eligible = pr.eligible_event_days(present, mev.WINDOW, max_missing=mev.MAX_MISSING)
    missing = wev.silence_missing(present)
    found = mev.add_common_flags(mev.find_events(panel, THETA_ANY, eligible))
    seen = panel[["qid", "day"]]
    episodes_from = first + timedelta(days=wev.EPISODE_SILENCE)
    labelled, _, _ = wev.label_month(
        found,
        seen,
        pd.Series(dtype="datetime64[ns]"),
        pd.Series(dtype="datetime64[ns]"),
        episodes_from,
    )
    labelled["silence_missing_max"] = labelled["day"].map(missing).astype("Int16")
    labelled["qid"] = "Q" + labelled["qid"].astype(str)
    out = events_dir(data_dir)
    for month, part in labelled.groupby(labelled["day"].dt.strftime("%Y-%m")):
        qid_mod.write_atomic(part.reset_index(drop=True), out / f"month={month}.parquet")
    return len(labelled)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="first", type=date.fromisoformat, default=OPEN_FIRST)
    ap.add_argument("--to", dest="last", type=date.fromisoformat, default=OPEN_LAST)
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    n = build(data_dir, args.first, args.last)
    sys.stdout.write(f"{events_dir(data_dir)}: событий B {n} ({args.first} – {args.last})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
