"""Протокол 0002: эпизоды нового явления (180 дней тишины), строки выборки внутри эпизода, размеры стран.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: события, панель и присутствие заданы вручную.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from p0002 import bounds as bd
from p0002 import sample as sp

T = pd.Timestamp
CAL = pd.date_range("2023-02-06", "2025-06-30", freq="D")


def di(day: str) -> int:
    return int((T(day) - sp.EPOCH).days)


def present_all(cal=CAL) -> pd.DataFrame:
    return pd.DataFrame(True, index=cal, columns=list(bd.COUNTRIES))


def ev(rows):
    df = pd.DataFrame(rows, columns=["qid", "country_code", "day", "views", "confirmed_day"])
    df["day"] = pd.to_datetime(df["day"])
    df["confirmed_day"] = pd.to_datetime(df["confirmed_day"])
    return df


def prev_table(rows):
    """(qid, день события, предыдущий активный день | None)."""
    return pd.DataFrame(
        [{"qid": q, "di": di(d), "prev": (di(p) if p else np.nan)} for q, d, p in rows]
    )


# ---------- тишина ----------


def test_previous_active_carries_over_chunks() -> None:
    a1 = pd.DataFrame({"qid": [1, 1, 2], "di": [10, 20, 15]})
    got1, carry = sp.previous_active(a1, pd.Series(dtype="float64"))
    assert got1["prev"].isna().tolist() == [True, False, True]
    a2 = pd.DataFrame({"qid": [1, 3], "di": [40, 41]})
    got2, carry = sp.previous_active(a2, carry)
    assert got2.set_index("qid").loc[1, "prev"] == 20 and np.isnan(
        got2.set_index("qid").loc[3, "prev"]
    )
    assert carry[1] == 40 and carry[2] == 15


def test_active_days_use_country_threshold() -> None:
    rows = pd.DataFrame({"qid": [1, 1, 2], "country_code": ["US", "BE", "US"],
                         "day": pd.to_datetime(["2024-05-01"] * 3), "views": [600, 600, 900]})  # fmt: skip
    act = sp.active_days(rows, {"US": 740, "BE": 537})
    assert set(act["qid"]) == {1, 2} and len(act) == 2  # QID 1 активен через BE, не через US


def test_silence_window_needs_180_observed_days_in_every_country() -> None:
    p = present_all()
    p.loc[: T("2023-09-19"), "US"] = False  # США до 20.09.2023
    ok = sp.silence_window_ok(p)
    assert not ok[T("2024-03-10")] and ok[T("2024-03-11")]  # ровно 7 дыр в окне допустимы


def test_episode_needs_180_quiet_days_and_a_good_window() -> None:
    e = ev([
        (1, "DE", "2024-06-01", 300, "2024-06-02"),   # тишина 200 дней → эпизод
        (2, "DE", "2024-06-01", 300, "2024-06-02"),   # активен 100 дней назад → не новое
        (3, "DE", "2024-06-01", 300, "2024-06-02"),   # никогда не был активен → эпизод
        (4, "DE", "2024-03-10", 300, "2024-03-11"),   # окно тишины негодно (до 17.03.2024)
    ])  # fmt: skip
    prev = prev_table([(1, "2024-06-01", "2023-11-14"), (2, "2024-06-01", "2024-02-22"),
                       (3, "2024-06-01", None), (4, "2024-03-10", None)])  # fmt: skip
    p = present_all()
    p.loc[: T("2023-09-19"), "US"] = False
    info = sp.episode_info(e, prev, sp.silence_window_ok(p))
    assert sorted(info["qid"]) == [1, 3]


def test_exactly_180_days_is_quiet_179_is_not() -> None:
    e = ev([(1, "DE", "2024-06-01", 300, "2024-06-02"), (2, "DE", "2024-06-01", 300, "2024-06-02")])
    d = di("2024-06-01")
    prev = pd.DataFrame({"qid": [1, 2], "di": [d, d], "prev": [d - 181, d - 180]})
    info = sp.episode_info(e, prev, sp.silence_window_ok(present_all()))
    assert sorted(info["qid"]) == [1]  # активность в d − 180 лежит в окне [d − 180, d − 1]


def test_episode_origins_are_same_day_events_known_at_t0() -> None:
    e = ev([
        (1, "DE", "2024-06-01", 300, "2024-06-02"),
        (1, "FR", "2024-06-01", 500, "2024-06-03"),   # подтверждено позже t0 → не источник
        (1, "PL", "2024-06-01", 100, "2024-06-02"),
    ])  # fmt: skip
    prev = prev_table([(1, "2024-06-01", None)])
    info = sp.episode_info(e, prev, sp.silence_window_ok(present_all())).iloc[0]
    assert info["t0"] == T("2024-06-02") and info["a"] == "DE" and info["n_origin"] == 2
    assert info["from_DE"] == 1 and info["from_PL"] == 1 and info["from_FR"] == 0


def test_one_phenomenon_gives_two_episodes_after_new_silence() -> None:
    e = ev([(1, "DE", "2024-04-01", 300, "2024-04-02"), (1, "DE", "2025-01-10", 300, "2025-01-11")])
    prev = prev_table([(1, "2024-04-01", None), (1, "2025-01-10", "2024-04-20")])
    info = sp.episode_info(e, prev, sp.silence_window_ok(present_all()))
    assert info["d"].tolist() == [T("2024-04-01"), T("2025-01-10")]


# ---------- строки ----------


def lookup_stub(keys: pd.DataFrame) -> pd.DataFrame:
    return keys.assign(views=200, n_projects=2)


def sizes_stub() -> pd.DataFrame:
    return pd.DataFrame(5.0, index=CAL, columns=list(bd.COUNTRIES))


def build_rows(events: pd.DataFrame, info: pd.DataFrame, splits=None) -> pd.DataFrame:
    return sp.sample_rows(info, events, present_all(), lookup_stub, {}, sizes_stub(),
                          splits or sp.SPLITS_TRAIN)  # fmt: skip


def prev_from_activity(events: pd.DataFrame, earlier: tuple[str, ...] = ()) -> pd.DataFrame:
    """Предыдущий активный день для каждого события — тем же кодом, что в конвейере."""
    days = [di(d) for d in earlier] + [int((d - sp.EPOCH).days) for d in events["day"]]
    qids = [1] * len(earlier) + events["qid"].tolist()
    act, _ = sp.previous_active(
        pd.DataFrame({"qid": qids, "di": days}).drop_duplicates(), pd.Series(dtype="float64")
    )
    return act


def one_episode(extra_events) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = ev([(1, "DE", "2025-01-10", 300, "2025-01-11"), *extra_events])
    prev = prev_from_activity(events, ("2024-04-20",))
    info = sp.episode_info(events, prev, sp.silence_window_ok(present_all()))
    info = info[info["d"] == T("2025-01-10")]
    assert len(info) == 1
    return events, info


def test_event_in_b_from_an_earlier_episode_does_not_remove_the_row() -> None:
    events, info = one_episode([(1, "FR", "2024-04-15", 300, "2024-04-16")])
    rows = build_rows(events, info)
    assert "FR" in set(rows["b"])  # прошлый эпизод не в счёт (§15.3)


def test_event_in_b_confirmed_by_t0_in_this_episode_removes_the_row() -> None:
    events, info = one_episode([(1, "FR", "2025-01-10", 300, "2025-01-11")])
    # FR — тоже источник (тот же день); событие PL в эпизоде, подтверждено к t0
    events = pd.concat([events, ev([(1, "PL", "2025-01-10", 50, "2025-01-12")])], ignore_index=True)
    rows = build_rows(events, info)
    assert "FR" not in set(rows["b"]) and "DE" not in set(rows["b"])
    assert "PL" in set(rows["b"])  # подтверждено после t0 → строка есть, y = 0
    assert rows.set_index("b").at["PL", "y"] == 0


def test_target_window_is_t0_plus_1_to_14() -> None:
    events, info = one_episode([
        (1, "FR", "2025-01-12", 300, "2025-01-13"),   # t0 + 1
        (1, "PL", "2025-01-25", 300, "2025-01-26"),   # t0 + 14
        (1, "GB", "2025-01-26", 300, "2025-01-27"),   # t0 + 15
    ])  # fmt: skip
    rows = build_rows(events, info).set_index("b")
    assert rows.at["FR", "y"] == 1 and rows.at["PL", "y"] == 1 and rows.at["GB", "y"] == 0
    assert rows.at["FR", "tau"] == 2  # лаг от дня события d


def test_holdout_rows_appear_only_when_asked() -> None:
    events = ev([(1, "DE", "2025-07-05", 300, "2025-07-06")])
    prev = prev_table([(1, "2025-07-05", None)])
    cal = pd.date_range("2023-02-06", "2025-12-31", freq="D")
    info = sp.episode_info(events, prev, sp.silence_window_ok(present_all(cal)))
    train = sp.sample_rows(
        info, events, present_all(cal), lookup_stub, {}, sizes_stub(), sp.SPLITS_TRAIN
    )
    assert train.empty
    sizes = pd.DataFrame(5.0, index=cal, columns=list(bd.COUNTRIES))
    test = sp.sample_rows(info, events, present_all(cal), lookup_stub, {}, sizes, sp.SPLITS_HOLDOUT)
    assert set(test["split"]) == {"test"}


def test_training_t0_stops_at_14_june() -> None:
    rows = []
    for day, conf in (("2025-06-13", "2025-06-14"), ("2025-06-14", "2025-06-15")):
        rows.append((int(day[-2:]), "DE", day, 300, conf))
    events = ev(rows)
    prev = prev_table([(13, "2025-06-13", None), (14, "2025-06-14", None)])
    info = sp.episode_info(events, prev, sp.silence_window_ok(present_all()))
    got = build_rows(events, info)
    assert set(got["t0"]) == {T("2025-06-14")}


def test_sizes_use_only_present_days_before_t() -> None:
    cal = pd.date_range("2024-01-01", "2024-02-29", freq="D")
    p = pd.DataFrame(True, index=cal, columns=list(bd.COUNTRIES))
    p.loc[T("2024-02-10"), "DE"] = False
    cov = pd.DataFrame(
        [{"day": d, "country_code": c, "rows": 1000} for d in cal for c in bd.COUNTRIES]
    )
    cov.loc[(cov["day"] == T("2024-02-10")) & (cov["country_code"] == "DE"), "rows"] = (
        10**9
    )  # отсутствие
    cov.loc[(cov["day"] == T("2024-02-20")) & (cov["country_code"] == "DE"), "rows"] = (
        10**9
    )  # сам день t
    s = sp.country_sizes(cov, p)
    assert np.isclose(s.at[T("2024-02-20"), "DE"], np.log1p(1000))
    assert s.at[T("2024-02-21"), "DE"] > np.log1p(1000)


def test_features_do_not_see_after_t0() -> None:
    events, info = one_episode([(1, "FR", "2025-01-20", 300, "2025-01-21")])
    base = build_rows(events, info)
    later = pd.concat([events, ev([(1, "GB", "2025-03-01", 900, "2025-03-02")])], ignore_index=True)
    again = build_rows(later, info)
    cols = [c for c in base.columns if c not in ("y", "tau")]
    pd.testing.assert_frame_equal(base[cols], again[cols])


def test_split_dates_match_the_protocol() -> None:
    assert sp.SPLITS_TRAIN["train"][1] == date(2025, 6, 14)
    assert sp.SPLITS_HOLDOUT["test"] == (date(2025, 7, 1), date(2025, 12, 15))


def test_sample_report_reads_only_training_files(tmp_path) -> None:
    from p0002 import sample_report as sr

    d = sp.samples_dir(tmp_path)
    d.mkdir(parents=True)
    from test_p0002_model import make_sample

    make_sample(500).assign(d=lambda x: x["t0"]).to_parquet(
        d / "theta=90_train.parquet", index=False
    )
    pd.DataFrame({"boom": [1]}).to_parquet(d / "theta=90_test.parquet", index=False)  # не читается
    text = sr.summary_markdown(sr.load(tmp_path))
    assert "| 90 | 500 |" in text
