"""Пары «источник → цель»: лаг, «не появилось», исключение уже охваченных целей и ненаблюдаемых дней.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: события собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from graph import pairs as gp

T = pd.Timestamp


def _ev(qid, country, day, common=False, confirmed=True, start="2024-03-01"):
    return {"qid": qid, "country_code": country, "day": T(day),
            "confirmed_day": T(day) if confirmed else pd.NaT, "common_s1": common,
            "episode_start": T(start)}  # fmt: skip


EVENTS = pd.DataFrame(
    [
        _ev("Q1", "DE", "2024-03-01"),
        _ev("Q1", "FR", "2024-03-04"),  # +3
        _ev("Q2", "DE", "2024-03-02", start="2024-03-02"),
        _ev("Q2", "FR", "2024-03-30", start="2024-03-02"),  # +28 — не в окне
        _ev("Q3", "FR", "2024-03-01", start="2024-03-01"),
        _ev("Q3", "DE", "2024-03-05", start="2024-03-01"),  # FR раньше DE — для DE→FR пара вне
        _ev("Q4", "DE", "2024-03-10", start="2024-03-10"),  # FR не наблюдалась 10.03
    ]
)


def test_pair_lags() -> None:
    src, first = gp.sources_and_targets(EVENTS)
    present = pd.Series(True, index=pd.date_range("2024-02-01", "2024-04-30"))
    present[T("2024-03-10")] = False
    first_fr = first[first["b"] == "FR"].drop(columns="b")
    lags = gp.pair_lags(src[src["a"] == "DE"], first_fr, present)
    assert sorted(lags["tau"].tolist()) == [
        0,
        3,
    ]  # Q1: +3; Q2: позже окна → 0; Q3 вне; Q4 не наблюдалась


def test_kernels_table_has_all_pairs() -> None:
    present = pd.DataFrame(
        True, index=pd.date_range("2024-02-01", "2024-04-30"), columns=["DE", "FR"]
    )
    table = gp.kernels(EVENTS, present).set_index(["a", "b"])
    assert set(table.index) == {("DE", "FR"), ("FR", "DE")}
    assert (
        table.loc[("DE", "FR"), "n_hits"] == 1 and "alpha" not in table
    )  # мало появлений — не подгоняется
