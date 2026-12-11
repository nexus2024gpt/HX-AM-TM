"""Эпизоды по странам охвата: новое явление после 180 дней тишины, перенос состояния между месяцами, пропуски.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: события и дни ≥ θ собраны вручную.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from world import events as we
from world import scope

T = pd.Timestamp
EMPTY = pd.Series(dtype="datetime64[ns]")


def _events(rows: list[tuple[int, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "qid": [r[0] for r in rows],
            "country_code": [r[1] for r in rows],
            "day": [T(r[2]) for r in rows],
        }
    )


def _seen(rows: list[tuple[int, str]]) -> pd.DataFrame:
    return pd.DataFrame({"qid": [r[0] for r in rows], "day": [T(r[1]) for r in rows]})


def test_first_180_days_open_no_episode() -> None:
    early = (scope.WINDOW_FIRST + timedelta(days=100)).isoformat()
    out, *_ = we.label_month(_events([(1, "DE", early)]), _seen([(1, early)]), EMPTY, EMPTY)
    assert not out["new_phenomenon"].iloc[0]
    assert pd.isna(out["episode_start"].iloc[0])


def test_new_phenomenon_and_followers_share_episode() -> None:
    ev = _events([(1, "DE", "2024-03-01"), (1, "FR", "2024-03-01"), (1, "PL", "2024-03-05")])
    seen = _seen([(1, "2024-03-01"), (1, "2024-03-02"), (1, "2024-03-05")])
    out, last, start = we.label_month(ev, seen, EMPTY, EMPTY)
    assert out["new_phenomenon"].tolist() == [True, True, False]  # общий старт DE и FR
    assert (out["episode_start"] == T("2024-03-01")).all()
    assert last[1] == T("2024-03-05") and start[1] == T("2024-03-01")


def test_recent_attention_elsewhere_blocks_new_phenomenon() -> None:
    # 100 дней назад явление было ≥ θ (в другой стране) — это не новое явление
    out, *_ = we.label_month(
        _events([(1, "DE", "2024-06-01")]),
        _seen([(1, "2024-06-01")]),
        pd.Series({1: T("2024-02-22")}),
        EMPTY,
    )
    assert not out["new_phenomenon"].iloc[0]


def test_state_carries_between_months() -> None:
    ev1 = _events([(1, "DE", "2024-03-01")])
    _, last, start = we.label_month(ev1, _seen([(1, "2024-03-01")]), EMPTY, EMPTY)
    # следующий месяц: событие в FR без нового эпизода относится к открытому в марте
    ev2 = _events([(1, "FR", "2024-04-10")])
    out, last, start = we.label_month(ev2, _seen([(1, "2024-04-10")]), last, start)
    assert not out["new_phenomenon"].iloc[0]
    assert out["episode_start"].iloc[0] == T("2024-03-01")
    # после 181 дня тишины — новый эпизод
    later = (date(2024, 4, 10) + timedelta(days=181)).isoformat()
    out, *_ = we.label_month(_events([(1, "GB", later)]), _seen([(1, later)]), last, start)
    assert out["new_phenomenon"].iloc[0] and out["episode_start"].iloc[0] == T(later)


def test_exactly_180_days_is_not_enough() -> None:
    day = (date(2024, 1, 1) + timedelta(days=180)).isoformat()
    out, *_ = we.label_month(
        _events([(1, "DE", day)]), _seen([(1, day)]), pd.Series({1: T("2024-01-01")}), EMPTY
    )
    assert not out["new_phenomenon"].iloc[0]


def test_silence_missing_counts_absent_days_before() -> None:
    days = pd.date_range("2024-01-01", periods=10, freq="D")
    present = pd.DataFrame({"DE": True, "FR": True}, index=days)
    present.loc[days[2:5], "FR"] = False  # три дня отсутствия FR
    miss = we.silence_missing(present, window=5)
    assert miss[days[2]] == 0  # сам день не входит в окно
    assert miss[days[5]] == 3
    assert miss[days[9]] == 1  # окно ушло вперёд: в нём остался один день отсутствия


def test_months_cover_window() -> None:
    m = scope.months()
    assert m[0] == "2023-02" and m[-1] == "2025-12" and len(m) == 35
