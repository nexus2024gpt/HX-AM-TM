"""Направленность пар: пары с ядром в обе стороны, дни первого появления по эпизодам.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: ядра и события собраны вручную.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from graph import directions as gd


def test_two_way_pairs_need_both_directions() -> None:
    kernels = pd.DataFrame({"a": ["DE", "AT", "FR", "DE"], "b": ["AT", "DE", "DE", "FR"],
                            "alpha": [0.03, 0.02, 0.01, np.nan]})  # fmt: skip
    assert gd.two_way_pairs(kernels) == [("AT", "DE")]


def test_first_days_from_events() -> None:
    events = pd.DataFrame({
        "qid": ["Q1", "Q1", "Q1"], "country_code": ["DE", "AT", "AT"],
        "day": pd.to_datetime(["2023-02-10", "2023-02-12", "2023-02-20"]),
        "confirmed_day": pd.to_datetime(["2023-02-11", "2023-02-13", "2023-02-21"]),
        "common_s1": [False, False, False], "episode_start": pd.to_datetime(["2023-02-10"] * 3),
    })  # fmt: skip
    days = gd.first_days(events)
    assert days.loc[("Q1", pd.Timestamp("2023-02-10")), "DE"] == 4  # 06.02 — начало окна
    assert days.loc[("Q1", pd.Timestamp("2023-02-10")), "AT"] == 6
