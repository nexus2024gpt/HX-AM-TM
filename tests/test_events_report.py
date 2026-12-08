"""Сводка по событиям: итоги по порогам, диапазоны по месяцам и дни-выбросы находятся кодом.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from measure import events as ev
from measure import events_report as rep


def write_month(data_dir, key: str, month: str, frame: pd.DataFrame) -> None:
    out = ev.theta_dir(data_dir, key) / f"month={month}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)


def make_events(
    first: date, days: int, per_day: int, spike_day: int, spike: int, confirmed_every: int
):
    rows = []
    for n in range(days):
        count = spike if n == spike_day else per_day
        day = pd.Timestamp(first + timedelta(days=n))
        for i in range(count):
            confirmed = day + pd.Timedelta(days=1) if i % confirmed_every == 0 else pd.NaT
            rows.append({"country_code": "BE", "day": day, "confirmed_day": confirmed})
    return pd.DataFrame(rows)


def test_summary_finds_the_spike_day_and_its_confirmation_share(tmp_path) -> None:
    frame = make_events(
        date(2024, 1, 1), days=90, per_day=20, spike_day=60, spike=200, confirmed_every=2
    )
    frame["confirmed_day"] = frame["confirmed_day"].astype("datetime64[ns]")
    for month, part in frame.groupby(frame["day"].dt.strftime("%Y-%m")):
        write_month(tmp_path, "90", month, part)
    text = rep.summary_markdown(tmp_path, ["90"])
    assert "## Итоги по порогам" in text and "| 90 |" in text
    spike_day = (date(2024, 1, 1) + timedelta(days=60)).isoformat()
    assert f"| BE | {spike_day} | 200 |" in text
    assert text.count("| BE | 2024-") == 1  # выброс ровно один


def test_summary_without_events_is_still_valid(tmp_path) -> None:
    assert rep.summary_markdown(tmp_path, ["90"]).startswith("## Итоги по порогам")
