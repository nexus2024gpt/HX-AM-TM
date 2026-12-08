"""Протокол 0002: модель с размерами стран, базовые уровни б1–б6, перекалибровка сдвигом свободного члена.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: выборка собрана генератором с фиксированным зерном.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from p0002 import bounds as bd
from p0002 import model as md

END = date(2025, 6, 14)


def make_sample(
    n: int = 8000, seed: int = 5, level: float = 0.02, first="2024-03-17", last="2025-06-14"
) -> pd.DataFrame:
    """Цель зависит от размера B (гравитация) и от пары (corr_p); частота дрейфует вниз."""
    rng = np.random.default_rng(seed)
    cols = bd.COUNTRIES
    days = pd.date_range(first, last, freq="D")
    t0 = days[rng.integers(0, len(days), size=n)]
    b = rng.choice(cols, size=n)
    a = rng.choice(cols, size=n)
    size_b = rng.normal(8, 1, n)
    corr_p = rng.beta(1, 25, size=n)
    drift = -1.0 * (t0 - t0.min()).days / 450
    z = np.log(level / (1 - level)) + 0.6 * (size_b - 8) + 20 * (corr_p - 0.04) + drift
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    df = pd.DataFrame({
        "qid": [f"Q{i}" for i in range(n)], "b": b, "a": a, "split": "train", "t0": t0, "d": t0, "y": y,
        "tau": np.where(y == 1, 3.0, np.nan), "n_origin": rng.choice([1, 2, 3], size=n, p=[0.9, 0.08, 0.02]),
        "log_views_d": rng.normal(5, 1, n), "log_views_T": rng.normal(5, 1, n), "growth": rng.lognormal(0, 0.3, n),
        "n_projects_d": rng.integers(1, 5, n).astype(float), "corr_p": corr_p, "corr_n": rng.integers(0, 5000, n),
        "corr_tau_mean": rng.uniform(1, 6, n), "log_size_a": rng.normal(8, 1, n), "log_size_b": size_b,
    })  # fmt: skip
    for c in cols:
        df[f"from_{c}"] = (df["a"] == c).astype("int8")
        df[f"to_{c}"] = (df["b"] == c).astype("int8")
    return df


def test_variants_are_nested_as_the_protocol_says() -> None:
    assert len(md.NAMES) == 24
    assert md.VARIANTS["base5"] == ["log_size_a", "log_size_b"]
    assert set(md.VARIANTS["model"]) - set(md.VARIANTS["base6"]) == {
        "corr_p",
        "log_corr_n",
        "corr_tau_mean",
    }
    assert set(md.VARIANTS["base5"]) < set(md.VARIANTS["base6"]) < set(md.VARIANTS["model"])


def test_delta_matches_the_recent_rate() -> None:
    s = make_sample()
    f = md.fit_variant(s, md.VARIANTS["model"], END)
    recent = s[s["t0"] >= pd.Timestamp("2024-12-17")]
    assert np.isclose(f.predict(recent).mean(), recent["y"].mean(), rtol=1e-6)
    assert f.delta < 0  # частота падает: последние 180 дней ниже среднего по обучению
    raw = f.predict(recent, recalibrated=False)
    assert np.allclose(
        np.log(raw / (1 - raw)) + f.delta,
        np.log(f.predict(recent) / (1 - f.predict(recent))),
        atol=1e-6,
    )


def test_solve_delta_refuses_degenerate_rates() -> None:
    with pytest.raises(ValueError):
        md.solve_delta(np.zeros(10), 0.0)


def test_baseline4_is_the_recent_rate_of_target_country() -> None:
    s = make_sample()
    s.loc[(s["b"] == "GB") & (s["t0"] < pd.Timestamp("2024-12-17")), "y"] = (
        1  # старые строки не в счёт
    )
    table = md.rate_by_target(s, END)
    recent = s[(s["t0"] >= pd.Timestamp("2024-12-17")) & (s["b"] == "GB")]
    assert table["GB"] == recent["y"].mean()


def test_predictions_do_not_depend_on_labels_of_predicted_rows() -> None:
    train = make_sample()
    test = make_sample(2000, seed=9, first="2025-07-01", last="2025-12-15")
    a, _ = md.predict_all(test, train, END)
    flipped = test.assign(y=1 - test["y"])
    b, _ = md.predict_all(flipped, train, END)
    pcols = [c for c in a.columns if c.startswith("p_")]
    pd.testing.assert_frame_equal(a[pcols], b[pcols])


def test_all_baselines_are_present_and_valid_probabilities() -> None:
    train = make_sample()
    out, info = md.predict_all(train.head(500), train, END)
    for col in (
        "p_model",
        "p_model_raw",
        "p_base1",
        "p_base2",
        "p_base3",
        "p_base4",
        "p_base5",
        "p_base6",
    ):
        assert out[col].between(0, 1).all() and out[col].notna().all(), col
    assert set(info["coefficients"]["base5"]) == {"log_size_a", "log_size_b", "intercept", "delta"}


def test_model_finds_pair_signal_that_base6_cannot() -> None:
    from ledger import score as sc

    train = make_sample(20000)
    test = make_sample(8000, seed=11)
    out, info = md.predict_all(test, train, END)
    y = out["y"].to_numpy()
    assert info["coefficients"]["model"]["corr_p"] > 0
    assert sc.brier(out["p_model"].to_numpy(), y) < sc.brier(out["p_base6"].to_numpy(), y)
    assert sc.brier(out["p_base6"].to_numpy(), y) <= sc.brier(out["p_base5"].to_numpy(), y) + 1e-4
