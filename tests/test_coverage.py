"""Покрытие стран: присутствие определяется порогом строк, пропуски и границы считаются по дням.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from collect import coverage as cv
from collect import wikimedia as wm


def make_day(tmp_path, day: date, counts: dict[str, int], min_views: int = 90) -> None:
    rows = []
    for cc, n in counts.items():
        rows += [
            {
                "country_code": cc,
                "project": "p",
                "page_id": i,
                "qid": f"Q{i}",
                "views": min_views + i,
            }
            for i in range(n)
        ]
    wm.write_parquet_atomic(pd.DataFrame(rows), wm.snapshot_path(tmp_path, day))
    wm.Manifest(tmp_path).add(wm.ManifestRow(day=day.isoformat(), status="ok", rows_kept=len(rows)))


def test_stray_rows_do_not_count_as_presence(tmp_path) -> None:
    make_day(tmp_path, date(2024, 1, 1), {"BE": 150, "NL": 2})
    make_day(tmp_path, date(2024, 1, 2), {"BE": 150})
    cov = cv.build(tmp_path)
    table = cv.summarize(cov, wm.read_manifest(tmp_path), ("BE", "NL"))
    be = table[table["страна"] == "BE"].iloc[0]
    nl = table[table["страна"] == "NL"].iloc[0]
    assert be["дней_присутствует"] == 2 and be["доля_дней"] == 1.0
    assert nl["дней_присутствует"] == 0 and nl["первый_день"] is None


def test_gap_and_boundaries(tmp_path) -> None:
    make_day(tmp_path, date(2024, 1, 1), {"UA": 200})
    make_day(tmp_path, date(2024, 1, 2), {"BE": 200})
    make_day(tmp_path, date(2024, 1, 3), {"BE": 200})
    make_day(tmp_path, date(2024, 1, 4), {"UA": 200})
    cov = cv.build(tmp_path)
    ua = cv.summarize(cov, wm.read_manifest(tmp_path), ("UA",)).iloc[0]
    assert ua["первый_день"] == date(2024, 1, 1) and ua["последний_день"] == date(2024, 1, 4)
    assert ua["макс_пропуск_дней"] == 2 and ua["пропуск_с"] == date(2024, 1, 2)


def test_missing_remote_days_are_not_in_coverage(tmp_path) -> None:
    make_day(tmp_path, date(2024, 1, 1), {"DE": 300})
    wm.Manifest(tmp_path).add(wm.ManifestRow(day="2024-01-02", status="missing_remote"))
    cov = cv.build(tmp_path)
    assert set(cov["day"].dt.date) == {date(2024, 1, 1)}


def test_reserve_days_are_not_read(tmp_path, monkeypatch) -> None:
    """Дни резерва в свод не входят, и их файл даже не открывается (ревизия правил 11.12.2026, Р3)."""
    make_day(tmp_path, date(2025, 12, 31), {"DE": 300})
    make_day(tmp_path, date(2026, 1, 1), {"DE": 300})
    make_day(tmp_path, date(2026, 6, 1), {"DE": 300})
    opened = []
    real = pd.read_parquet
    monkeypatch.setattr(
        cv.pd, "read_parquet", lambda path, **kw: opened.append(str(path)) or real(path, **kw)
    )
    cov = cv.build(tmp_path)
    assert set(cov["day"].dt.date) == {date(2025, 12, 31), date(2026, 6, 1)}
    assert not any("2026-01-01" in p for p in opened)
