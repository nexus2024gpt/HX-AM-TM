"""Языковой профиль: доли по разделам Википедии, близость пары — пересечение профилей; резерв не читается.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: снимки A собраны вручную.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from collect import wikimedia as wm
from countries import language_profile as lp
from lock.registry import LockedData


def _day(tmp_path, day: date, rows: list[tuple[str, str, int]]) -> None:
    df = pd.DataFrame(rows, columns=["country_code", "project", "views"])
    df["page_id"], df["qid"] = 0, "Q1"
    wm.write_parquet_atomic(df, wm.snapshot_path(tmp_path, day))


def test_profile_and_closeness(tmp_path) -> None:
    _day(tmp_path, date(2023, 3, 1), [("AT", "de.wikipedia", 90), ("AT", "en.wikipedia", 10),
                                     ("CH", "de.wikipedia", 60), ("CH", "fr.wikipedia", 40),
                                     ("CH", "commons.wikimedia", 999)])  # fmt: skip
    prof = lp.build(tmp_path, date(2023, 3, 1), date(2023, 3, 1), 1)
    assert (
        prof.loc[(prof.country_code == "CH") & (prof.project == "de.wikipedia"), "share"].item()
        == 0.6
    )
    close = lp.closeness(prof)
    assert close[("AT", "CH")] == pytest.approx(0.6)  # min(0,9; 0,6) по de, остальное не общее
    assert close[("AT", "CH")] == close[("CH", "AT")]


def test_reserve_refused(tmp_path) -> None:
    with pytest.raises(LockedData):
        lp.build(tmp_path, date(2025, 12, 1), date(2026, 2, 1))
