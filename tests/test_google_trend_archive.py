"""Архив Google Trending Now: строки с днями резерва отбрасываются при разборе и только считаются.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: строки собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from collect import google_trend_archive as gta


def _row(start, end="", collected="2025-12-01"):
    return {"trends": "x", "location": "DE", "start_time": start, "end_time": end,
            "first_collection_date": collected, "last_collection_date": collected,
            "collection_date": collected}  # fmt: skip


def test_reserve_rows_dropped_by_any_date() -> None:
    frame = pd.DataFrame(
        [
            _row("2025-12-30 10:00:00", "2025-12-31 10:00:00", "2025-12-31"),  # вне резерва
            _row("2025-12-31 20:00:00", "2026-01-01 02:00:00", "2026-01-01"),  # конец в резерве
            _row("2026-01-02 08:00:00", "", "2026-01-02"),  # старт в резерве
            _row("2026-05-31 23:00:00", "", "2026-06-01"),  # последний день резерва
            _row("2026-06-01 00:00:00", "", "2026-06-01"),  # после резерва
        ]
    )
    kept, dropped = gta.drop_reserve(frame)
    assert dropped == 3
    assert kept["start_time"].dt.strftime("%Y-%m-%d").tolist() == ["2025-12-30", "2026-06-01"]


def test_missing_end_is_not_a_reserve_day() -> None:
    kept, dropped = gta.drop_reserve(pd.DataFrame([_row("2025-11-01 10:00:00", "NA")]))
    assert dropped == 0 and kept["end_time"].isna().all()
