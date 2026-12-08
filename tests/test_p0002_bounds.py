"""Протокол 0002: границы данных этапа, замок периода, события только по данным до границы.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: присутствие, покрытие и панель собраны вручную.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from identity import qid as qid_mod
from p0002 import bounds as bd
from p0002 import events as pe
from p0002 import lock

DAYS = pd.date_range("2025-04-01", "2026-01-10", freq="D")


def write_presence(tmp_path) -> None:
    rows = [
        {"day": d, "country_code": c, "present": True, "reason": "ok"}
        for d in DAYS
        for c in bd.COUNTRIES
    ]
    (tmp_path / "derived").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(tmp_path / "derived" / "presence.parquet", index=False)


def write_panel(path, rows: list[tuple[str, str, str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["day", "country_code", "qid", "views"])
    df["day"] = pd.to_datetime(df["day"])
    df["n_projects"] = 1
    df["n_rows"] = 1
    df.to_parquet(path, index=False)


@pytest.fixture
def data(tmp_path):
    write_presence(tmp_path)
    # июнь — общая панель 0001
    write_panel(qid_mod.panel_path(tmp_path, "2025-06"), [
        ("2025-06-10", "DE", "Q1", 300), ("2025-06-11", "DE", "Q1", 300),   # подтверждено внутри июня
        ("2025-06-29", "DE", "Q2", 300), ("2025-06-30", "DE", "Q2", 300),   # подтверждено 30.06
        ("2025-06-30", "FR", "Q3", 300),                                    # подтверждение было бы 01.07
    ])  # fmt: skip
    # июль: панель 0001 (не должна читаться) и панель 0002
    write_panel(
        qid_mod.panel_path(tmp_path, "2025-07"),
        [("2025-07-01", "FR", "Q3", 999), ("2025-07-02", "PL", "Q666", 999)],
    )
    write_panel(
        tmp_path / "derived" / "p0002" / "panel" / "month=2025-07.parquet",
        [("2025-07-01", "FR", "Q3", 300), ("2025-07-05", "GB", "Q4", 300)],
    )
    write_panel(
        tmp_path / "derived" / "p0002" / "panel" / "month=2026-01.parquet",
        [("2026-01-02", "GB", "Q5", 300)],
    )
    return tmp_path


# ---------- границы ----------


def test_2026_is_never_readable_even_after_opening() -> None:
    with pytest.raises(bd.DataBoundaryError):
        bd.check_day(date(2026, 1, 1), date(2026, 12, 31))
    with pytest.raises(bd.DataBoundaryError):
        bd.check_day(date(2025, 7, 1), bd.TRAIN_CUTOFF)
    bd.check_day(date(2025, 6, 30), bd.TRAIN_CUTOFF)


def test_dates_leave_room_for_window_and_confirmation() -> None:
    from datetime import timedelta

    horizon_and_confirm = timedelta(days=14 + 2)
    assert bd.TRAIN_T0_LAST + horizon_and_confirm == bd.TRAIN_CUTOFF
    assert bd.HOLDOUT_T0_LAST + horizon_and_confirm == bd.DATA_CUTOFF
    assert bd.DEV_FIT_LAST + horizon_and_confirm < bd.DEV_VALID_FIRST
    assert (bd.TRAIN_T0_LAST - bd.RECENT_FIRST).days == 179  # 180 дней включительно


def test_cutoff_moves_only_with_the_lock(data) -> None:
    assert bd.cutoff(data) == bd.TRAIN_CUTOFF
    lock.open_period(data, {"run_ids": ["x"]})
    assert bd.cutoff(data) == bd.DATA_CUTOFF


def test_second_opening_is_refused_and_lock_is_kept(data) -> None:
    first = lock.open_period(data, {"run_ids": ["a"], "git_sha": "abc1234"})
    with pytest.raises(lock.HoldoutAlreadyOpened):
        lock.open_period(data, {"run_ids": ["b"]})
    assert lock.read(data) == first and "opened" in first


def test_panel_is_clamped_to_the_limit(data) -> None:
    rows = bd.load_panel(data, date(2025, 6, 1), date(2025, 7, 31), bd.TRAIN_CUTOFF)
    assert rows["day"].max() == pd.Timestamp("2025-06-30")
    with pytest.raises(bd.DataBoundaryError):
        bd.load_panel(data, date(2025, 7, 1), date(2025, 7, 31), bd.TRAIN_CUTOFF)


def test_july_comes_only_from_the_0002_panel_and_2026_never(data) -> None:
    rows = bd.load_panel(data, date(2025, 6, 1), date(2026, 1, 31), bd.DATA_CUTOFF)
    assert 666 not in set(rows["qid"])  # файл панели 0001 за 07.2025 не читается
    assert rows.loc[rows["qid"] == 3, "views"].max() == 300
    assert rows["day"].max() <= pd.Timestamp("2025-12-31")


def test_presence_and_coverage_stop_at_the_limit(data) -> None:
    wide = bd.read_presence(data, bd.TRAIN_CUTOFF)
    assert wide.index.max() == pd.Timestamp("2025-06-30") and list(wide.columns) == list(
        bd.COUNTRIES
    )


# ---------- события ----------


def test_confirmation_after_the_limit_does_not_happen(data) -> None:
    eligible = pe.eligibility(bd.read_presence(data, bd.TRAIN_CUTOFF))
    pe.build_month(data, "2025-06", {"200": 200}, eligible, bd.TRAIN_CUTOFF)
    got = pd.read_parquet(pe.theta_dir(data, "200") / "month=2025-06.parquet").set_index("qid")
    assert pd.notna(got.at["Q1", "confirmed_day"]) and pd.notna(got.at["Q2", "confirmed_day"])
    assert pd.isna(got.at["Q3", "confirmed_day"])  # 01.07 до открытия не видно


def test_after_opening_the_same_event_is_confirmed(data) -> None:
    eligible = pe.eligibility(bd.read_presence(data, bd.DATA_CUTOFF))
    pe.build_month(data, "2025-06", {"200": 200}, eligible, bd.DATA_CUTOFF)
    got = pd.read_parquet(pe.theta_dir(data, "200") / "month=2025-06.parquet").set_index("qid")
    assert got.at["Q3", "confirmed_day"] == pd.Timestamp("2025-07-01")


def test_month_after_the_limit_is_refused(data) -> None:
    eligible = pe.eligibility(bd.read_presence(data, bd.TRAIN_CUTOFF))
    with pytest.raises(bd.DataBoundaryError):
        pe.build_month(data, "2025-07", {"200": 200}, eligible, bd.TRAIN_CUTOFF)


def test_load_events_hides_confirmations_after_the_limit(data) -> None:
    eligible = pe.eligibility(bd.read_presence(data, bd.DATA_CUTOFF))
    pe.build_month(data, "2025-06", {"200": 200}, eligible, bd.DATA_CUTOFF)
    got = pe.load_events(data, "200", bd.TRAIN_CUTOFF).set_index("qid")
    assert pd.isna(got.at["Q3", "confirmed_day"])


def test_country_threshold_is_computed_once(data) -> None:
    path = pe.events_dir(data) / "thresholds.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"theta_c": {c: 123 for c in bd.COUNTRIES}}), encoding="utf-8")
    assert pe.thresholds(data) == {c: 123 for c in bd.COUNTRIES}
