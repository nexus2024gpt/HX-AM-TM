"""Выборка и признаки: единица строки, цель, границы выборок, утечки из будущего.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from explain import features as ft

START = date(2024, 1, 1)
CAL = pd.date_range(START, periods=450, freq="D", name="day")
TRAIN_END = START + timedelta(days=273)  # 2024-09-30
TEST_FIRST = START + timedelta(days=274)
TEST_END = START + timedelta(days=380)


def day(n: int) -> pd.Timestamp:
    return pd.Timestamp(START + timedelta(days=n))


def events(spec: list[tuple[str, str, int, int]]) -> pd.DataFrame:
    """spec: (QID, страна, день события, лаг подтверждения в днях); просмотры 100 + номер дня."""
    rows = [
        {
            "qid": q,
            "country_code": c,
            "day": day(n),
            "views": 100 + n % 7,
            "confirmed_day": day(n + lag),
        }
        for q, c, n, lag in spec
    ]
    out = pd.DataFrame(rows)
    out["confirmed_day"] = out["confirmed_day"].astype("datetime64[ns]")
    return out


def all_eligible() -> pd.DataFrame:
    return pd.DataFrame(True, index=CAL, columns=list(ft.COUNTRIES))


def lookup(views_by_day: dict | None = None):
    """Просмотры по ключам; по умолчанию 100 в день события и 2 раздела."""
    table = views_by_day or {}

    def fn(keys: pd.DataFrame) -> pd.DataFrame:
        out = keys.copy()
        out["views"] = [
            table.get((q, c, d), 100)
            for q, c, d in zip(out["qid"], out["country_code"], out["day"], strict=True)
        ]
        out["n_projects"] = 2
        return out

    return fn


def build(spec, elig=None, trials=None, views=None) -> pd.DataFrame:
    return ft.build_samples(
        events(spec),
        elig if elig is not None else all_eligible(),
        lookup(views),
        trials or {},
        train_end=TRAIN_END,
        test_first=TEST_FIRST,
        test_end=TEST_END,
    )


def row(sample: pd.DataFrame, q: str, b: str) -> pd.Series:
    sub = sample[(sample["qid"] == q) & (sample["b"] == b)]
    assert len(sub) == 1, f"{q}/{b}: строк {len(sub)}"
    return sub.iloc[0]


# ---------- единица строки ----------


def test_one_row_per_target_country_at_confirmation_day() -> None:
    s = build([("Q1", "BE", 100, 1)])
    assert len(s) == 6 and set(s["b"]) == set(ft.COUNTRIES) - {"BE"}
    r = row(s, "Q1", "DE")
    assert r["t0"] == day(101) and r["d"] == day(100) and r["a"] == "BE"
    assert r["n_origin"] == 1 and r["from_BE"] == 1 and r["from_DE"] == 0 and r["to_DE"] == 1
    assert r["split"] == "train" and r["y"] == 0


def test_only_the_first_event_makes_rows() -> None:
    s = build([("Q1", "BE", 100, 1), ("Q1", "DE", 150, 1), ("Q1", "BE", 200, 1)])
    assert set(s["t0"]) == {day(101)}  # повторные события не порождают новых строк
    assert len(s) == 6


def test_same_day_origin_countries_are_features_not_rows() -> None:
    s = build([("Q1", "BE", 100, 1), ("Q1", "DE", 100, 1)])
    assert set(s["b"]) == set(ft.COUNTRIES) - {"BE", "DE"}
    assert (s["n_origin"] == 2).all() and (s["from_DE"] == 1).all() and (s["from_BE"] == 1).all()


# ---------- цель ----------


def test_target_window_boundaries_and_lag() -> None:
    s = build(
        [
            ("Q1", "BE", 100, 1),  # t0 = 101, окно [102, 115]
            ("Q1", "DE", 105, 1),  # внутри, лаг 5 от дня первого события
            ("Q1", "FR", 115, 1),  # последний день окна
            ("Q1", "GB", 116, 1),  # день после окна
            ("Q1", "PL", 101, 2),  # произошло, но к t0 не подтверждено: строка остаётся, y = 0
        ]
    )
    assert row(s, "Q1", "DE")["y"] == 1 and row(s, "Q1", "DE")["tau"] == 5
    assert row(s, "Q1", "FR")["y"] == 1 and row(s, "Q1", "FR")["tau"] == 15
    assert row(s, "Q1", "GB")["y"] == 0 and np.isnan(row(s, "Q1", "GB")["tau"])
    assert row(s, "Q1", "PL")["y"] == 0


def test_b_with_event_confirmed_before_t0_has_no_row() -> None:
    # день первого события 100; у DE событие в день 101, подтверждено в день 102 — но t0 = 102
    # (первое подтверждение BE позже) → к t0 событие DE уже известно, строки DE нет
    s = build([("Q1", "BE", 100, 2), ("Q1", "DE", 101, 1)])
    assert "DE" not in set(s["b"])


def test_ineligible_target_window_drops_the_row() -> None:
    elig = all_eligible()
    elig.loc[day(105), "DE"] = False  # в окне [102, 115] у DE нет присутствия
    s = build([("Q1", "BE", 100, 1)], elig=elig)
    assert "DE" not in set(s["b"]) and {"GB", "US", "FR", "PL", "UA"} <= set(s["b"])


# ---------- выборки ----------


def test_split_boundaries_and_embargo() -> None:
    last_train = (TRAIN_END - START).days - ft.HORIZON  # 259
    first_test = (TEST_FIRST - START).days  # 274
    last_test = (TEST_END - START).days - ft.HORIZON  # 366
    spec = [
        (f"Q{t}", "BE", t - 1, 1)
        for t in (last_train, last_train + 1, first_test - 1, first_test, last_test, last_test + 1)
    ]
    s = build(spec)
    got = s.groupby("t0")["split"].first()
    assert got[day(last_train)] == "train" and got[day(first_test)] == "test"
    assert got[day(last_test)] == "test"
    assert day(last_train + 1) not in got.index  # исход вышел бы в проверку
    assert day(first_test - 1) not in got.index
    assert day(last_test + 1) not in got.index  # исход ещё не наступил


# ---------- признаки ----------


def test_views_and_growth_come_from_panel() -> None:
    s = build(
        [("Q1", "BE", 100, 1)],
        views={("Q1", "BE", day(100)): 150, ("Q1", "BE", day(101)): 300},
    )
    r = row(s, "Q1", "DE")
    assert r["log_views_T"] == np.log1p(300)
    assert r["n_projects_d"] == 2
    views_d = 100 + 100 % 7  # просмотры в событии: events() кладёт 100 + день % 7
    assert r["log_views_d"] == np.log1p(views_d)
    assert abs(r["growth"] - (300 + 1) / (views_d + 1)) < 1e-12


def test_corridor_feature_counts_only_closed_trials() -> None:
    t0 = 101
    trials = {
        ("BE", "DE"): pd.DataFrame(
            {
                "day": [day(t0 - 18), day(t0 - 16), day(t0 - 15)],
                "hit": [True, False, True],
                "tau": [4.0, np.nan, 2.0],
            }
        )
    }
    r = row(build([("Q1", "BE", 100, 1)], trials=trials), "Q1", "DE")
    # закрыты испытания не позже t0 − 16: первые два (попадание и промах); третье ещё идёт
    assert r["corr_n"] == 2 and r["corr_p"] == 0.5 and r["corr_tau_mean"] == 4.0
    assert row(build([("Q1", "BE", 100, 1)], trials=trials), "Q1", "GB")["corr_n"] == 0


def test_corridor_feature_is_frozen_at_training_end_for_test_rows() -> None:
    t0 = (TEST_FIRST - START).days + 20
    late = day((TRAIN_END - START).days - 10)  # испытание ещё не закрыто на конец обучения
    early = day((TRAIN_END - START).days - 30)
    trials = {
        ("BE", "DE"): pd.DataFrame({"day": [early, late], "hit": [True, True], "tau": [3.0, 3.0]})
    }
    s = build([("Q1", "BE", t0 - 1, 1)], trials=trials)
    r = row(s, "Q1", "DE")
    assert r["split"] == "test" and r["corr_n"] == 1  # поздние испытания проверка не видит


# ---------- утечки ----------


def test_no_feature_uses_data_after_t0() -> None:
    base = [
        ("Q1", "BE", 100, 1), ("Q2", "DE", 120, 1), ("Q3", "US", 140, 1),
        ("Q1", "DE", 108, 1), ("Q2", "FR", 125, 1),
    ]  # fmt: skip
    trials = {
        ("BE", "DE"): pd.DataFrame(
            {"day": [day(10), day(60)], "hit": [True, False], "tau": [3.0, np.nan]}
        )
    }
    # возмущение: новые события и испытания, которые происходят строго после t0 каждой строки базы
    t_last = 141  # t0 последней строки базы
    extra = [("Q9", "PL", t_last + 5, 1), ("Q3", "GB", t_last + 5, 1), ("Q8", "BE", t_last + 20, 1)]
    more_trials = {
        ("BE", "DE"): pd.DataFrame(
            {
                "day": [day(10), day(60), day(t_last + 30)],
                "hit": [True, False, True],
                "tau": [3.0, np.nan, 9.0],
            }
        )
    }
    a = build(base, trials=trials)
    b = build(base + extra, trials=more_trials)
    keys = ["qid", "b"]
    feature_cols = [c for c in a.columns if c not in ("y", "tau")]
    joined = a.merge(b, on=keys, suffixes=("_a", "_b"))
    assert len(joined) == len(a)  # ни одна базовая строка не пропала и не появилась из-за будущего
    for c in feature_cols:
        if c in keys:
            continue
        assert (joined[f"{c}_a"] == joined[f"{c}_b"]).all(), (
            f"признак {c} зависит от данных после t0"
        )
