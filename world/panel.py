"""Панель «день × страна × явление» по странам охвата (PIPELINE, шаг 2 — для всех видимых стран).

    python -m world.panel                     # все месяцы окна, уже собранные пропускаются
    python -m world.panel --from 2024-01 --to 2024-03 --force

Правила те же, что у `identity.qid` (просмотры явления — сумма по языковым разделам, сверка месяца со
снимками), выход свой — `derived/world/panel/month=YYYY-MM.parquet`, чтобы не задеть панель протоколов
0001 и 0002. Перед чтением снимков месяца проверяется печать источника A.

@invariant: снимки только читаются; дни вне окна 06.02.2023 – 31.12.2025 в панель не попадают
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from collect.config import read_env
from identity import qid as qid_mod
from seal.registry import SOURCE_A, check_range
from world import scope


def panel_path(data_dir: Path, month: str) -> Path:
    return scope.world_dir(data_dir) / "panel" / f"month={month}.parquet"


def month_bounds(month: str) -> tuple[date, date]:
    days = qid_mod.month_days(month)
    return max(days[0], scope.WINDOW_FIRST), min(days[-1], scope.WINDOW_LAST)


def build_month(data_dir: Path, month: str, countries: tuple[str, ...]) -> tuple[int, list[str]]:
    """Собрать, сверить и записать месяц; (строк панели, замечания сверки)."""
    first, last = month_bounds(month)
    check_range(data_dir, SOURCE_A, first, last)
    rows = qid_mod.load_month(data_dir, month, countries)
    rows = rows[(rows["day"] >= pd.Timestamp(first)) & (rows["day"] <= pd.Timestamp(last))]
    if rows.empty:
        return 0, []
    panel = qid_mod.build_panel(rows)
    problems = qid_mod.verify(rows, panel)
    if not problems:
        qid_mod.write_atomic(panel, panel_path(data_dir, month))
    return len(panel), problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Панель по странам охвата")
    ap.add_argument("--from", dest="first", default=scope.months()[0])
    ap.add_argument("--to", dest="last", default=scope.months()[-1])
    ap.add_argument("--force", action="store_true", help="пересобрать уже собранные месяцы")
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    countries = scope.countries(data_dir)
    bad = 0
    for month in [m for m in scope.months() if args.first <= m <= args.last]:
        if panel_path(data_dir, month).is_file() and not args.force:
            continue
        n, problems = build_month(data_dir, month, countries)
        sys.stdout.write(
            f"{month}: строк {n}" + (f"; СВЕРКА: {problems}" if problems else "") + "\n"
        )
        sys.stdout.flush()
        bad += bool(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
