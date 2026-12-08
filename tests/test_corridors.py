"""Переходы и коридоры: границы лага, отбор событий, биномиальный тест на заложенном коридоре, Холм.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: события собраны вручную или генератором
с фиксированным зерном.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from measure import corridors as co
from measure import transitions as tr

START = date(2023, 1, 1)
NDAYS = 600
CAL = pd.date_range(START, periods=NDAYS, freq="D", name="day")
TRAIN_FIRST = START
TRAIN_END = START + timedelta(days=499)


def events(
    spec: list[tuple[str, str, int]], confirmed: bool = True, common: bool = False
) -> pd.DataFrame:
    """spec: (QID, страна, номер дня) → таблица событий в формате `measure.events`."""
    rows = []
    for q, c, n in spec:
        day = pd.Timestamp(START + timedelta(days=n))
        rows.append(
            {
                "qid": q,
                "country_code": c,
                "day": day,
                "confirmed_day": day + pd.Timedelta(days=1) if confirmed else pd.NaT,
                "common_s0": common,
                "common_s1": common,
            }
        )
    out = pd.DataFrame(rows)
    out["confirmed_day"] = out["confirmed_day"].astype("datetime64[ns]")
    return out


def eligible(countries=("A", "B", "C")) -> pd.DataFrame:
    return pd.DataFrame(True, index=CAL, columns=list(countries))


# ---------- переходы ----------


def test_lag_bounds_are_one_to_fourteen() -> None:
    a = events([("Q1", "A", 100), ("Q2", "A", 100), ("Q3", "A", 100), ("Q4", "A", 100)])
    b = events([("Q1", "B", 100), ("Q2", "B", 101), ("Q3", "B", 114), ("Q4", "B", 115)])
    out = tr.transitions_between(a, b, "A", "B").set_index("qid")
    assert set(out.index) == {"Q2", "Q3"}  # лаг 0 и 15 — не переход
    assert out.at["Q2", "tau"] == 1 and out.at["Q3", "tau"] == 14


def test_transitions_need_the_same_qid_and_direction() -> None:
    a = events([("Q1", "A", 100)])
    b = events([("Q9", "B", 103), ("Q1", "B", 98)])  # другой QID; событие B раньше A
    assert tr.transitions_between(a, b, "A", "B").empty


def test_s1_drops_unconfirmed_and_common_events() -> None:
    base = events([("Q1", "A", 100)])
    assert len(tr.select_events(base, "S1")) == 1
    assert tr.select_events(events([("Q1", "A", 100)], confirmed=False), "S1").empty
    assert tr.select_events(events([("Q1", "A", 100)], common=True), "S1").empty
    # правило S0 берёт неподтверждённые, но тоже не общие
    assert len(tr.select_events(events([("Q1", "A", 100)], confirmed=False), "S0")) == 1
    assert tr.select_events(events([("Q1", "A", 100)], common=True), "S0").empty


def test_unknown_rule_is_an_error() -> None:
    try:
        tr.select_events(events([("Q1", "A", 1)]), "S9")
    except ValueError:
        return
    raise AssertionError("ожидали ValueError")


# ---------- Холм и окно ----------


def test_holm_matches_the_textbook_example() -> None:
    assert co.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert co.holm([0.5]) == [0.5]
    assert co.holm([0.4, 0.9]) == [0.8, 0.9]  # не больше единицы и монотонно


def test_window_ok_marks_the_fourteen_days_before_a_gap() -> None:
    el = pd.Series(True, index=CAL)
    el.iloc[300] = False
    ok = co.window_ok(el)
    assert not ok.iloc[286:300].any()  # t = 286…299: день 300 попадает в окно t+1…t+14
    assert ok.iloc[285] and ok.iloc[300]


# ---------- коридор на синтетике ----------


def planted(shuffle: bool = False) -> pd.DataFrame:
    """A → B заложен на 300 QID (лаг 2–5 дней); фон — независимые события; страна C — только фон."""
    rng = np.random.default_rng(11)
    spec = []
    for i in range(300):
        d = int(rng.integers(30, 430))
        spec += [(f"Q{i}", "A", d), (f"Q{i}", "B", d + int(rng.integers(2, 6)))]
    for i in range(300, 3300):
        spec += [
            (f"Q{i}", "A", int(rng.integers(30, 430))),
            (f"Q{i}", "B", int(rng.integers(30, 430))),
        ]
    for i in range(0, 3300, 3):
        spec.append((f"Q{i}", "C", int(rng.integers(30, 430))))
    df = events(spec)
    if shuffle:
        mask = df["country_code"] == "A"
        df.loc[mask, "day"] = rng.permutation(df.loc[mask, "day"].to_numpy())
    return df


def test_planted_corridor_is_found_and_reverse_is_not() -> None:
    table = co.corridor_table(planted(), eligible(), "S1", TRAIN_FIRST, TRAIN_END).set_index(
        ["a", "b"]
    )
    ab = table.loc[("A", "B")]
    assert ab["status"] == "corridor" and ab["p_holm"] < 1e-6
    assert (
        ab["lift"] > 3 and ab["p_ab"] > 0.1
    )  # ожидаемо: (300 + 3000·0,035) / 3300 ≈ 0,12 против p0 ≈ 0,029
    assert 2 <= ab["tau_median"] <= 5
    assert table.loc[("B", "A")]["status"] == "no"  # событие A раньше B: обратного перехода нет
    # направленность: заложено 300 пар «A первым», фон добавляет ≈ по 105 пар в обе стороны → доля ≈ 0,75
    assert 0.65 < ab["dir_share"] < 0.9 and ab["p_dir"] < 1e-6
    assert 0.1 < table.loc[("B", "A")]["dir_share"] < 0.35
    assert table.loc[("A", "C")]["status"] == "no" and table.loc[("C", "B")]["status"] == "no"


def test_shuffled_dates_destroy_the_corridor() -> None:
    table = co.corridor_table(planted(shuffle=True), eligible(), "S1", TRAIN_FIRST, TRAIN_END)
    ab = table.set_index(["a", "b"]).loc[("A", "B")]
    assert ab["status"] == "no" and ab["lift"] < 3


def test_ineligible_b_window_gives_no_trials() -> None:
    el = eligible()
    el["B"] = False
    s = co.pair_stats(
        tr.select_events(planted(), "S1").query("country_code == 'A'"),
        tr.select_events(planted(), "S1").query("country_code == 'B'"),
        co.window_ok(el["B"]),
        TRAIN_FIRST,
        TRAIN_END,
    )
    assert s["n"] == 0 and s["p_value"] == 1.0


def test_events_after_training_end_are_not_used() -> None:
    late = START + timedelta(days=520)  # после train_end
    a = events([("Q1", "A", (late - START).days)])
    b = events([("Q1", "B", (late - START).days + 3)])
    s = co.pair_stats(a, b, co.window_ok(eligible()["B"]), TRAIN_FIRST, TRAIN_END)
    assert s["n"] == 0


def test_corridor_table_has_a_row_per_directed_pair() -> None:
    table = co.corridor_table(planted(), eligible(), "S1", TRAIN_FIRST, TRAIN_END)
    assert len(table) == 6 and set(table["status"]) <= {"corridor", "no"}
    assert {
        "a",
        "b",
        "n_a",
        "k_ab",
        "p_ab",
        "p_ba",
        "p0",
        "lift",
        "tau_median",
        "tau_iqr",
        "p_value",
        "p_holm",
    } <= set(table.columns)
