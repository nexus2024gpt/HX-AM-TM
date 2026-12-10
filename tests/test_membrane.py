"""Срезы мембраны: разбор ответов IODA и OONI; дни без измерений — отсутствие строк, а не ноль.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: ответы API собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from collect import membrane as mb


def test_parse_ioda_keeps_events_and_time() -> None:
    payload = {"data": [{"location": "country/IQ", "start": 1675653000, "duration": 1200,
                         "datasource": "bgp", "method": "median", "score": 53.2}]}  # fmt: skip
    frame = mb.parse_ioda(payload, "IQ")
    assert frame.loc[0, "country_code"] == "IQ" and frame.loc[0, "duration"] == 1200
    assert frame.loc[0, "start"] == pd.Timestamp("2023-02-06 03:10:00", tz="UTC")


def test_parse_ooni_by_day_and_empty_answer() -> None:
    payload = {"result": [{"measurement_start_day": "2023-02-06", "measurement_count": 3, "ok_count": 2,
                           "anomaly_count": 1, "confirmed_count": 0, "failure_count": 0}]}  # fmt: skip
    frame = mb.parse_ooni(payload, "TR", "www.wikipedia.org")
    assert frame.loc[0, "anomaly_count"] == 1 and frame.loc[0, "domain"] == "www.wikipedia.org"
    assert mb.parse_ooni({"result": []}, "TR", "en.wikipedia.org").empty
    assert mb.parse_ioda({"data": None}, "DE").empty


def test_window_ends_before_reserve() -> None:
    assert mb._epoch(mb.WINDOW_LAST, end=True) < pd.Timestamp("2026-01-01", tz="UTC").timestamp()
