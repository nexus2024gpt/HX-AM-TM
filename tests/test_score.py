"""Меры оценки: ответы известны заранее (идеальный прогноз, константа, тождество Мёрфи, бутстреп по дням).

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

import numpy as np

from ledger import score as sc


def sample(n: int = 4000, seed: int = 3):
    rng = np.random.default_rng(seed)
    p = rng.beta(1, 30, size=n)  # прогнозы около 3 %
    y = (rng.random(n) < p).astype(int)  # исходы, согласованные с прогнозом
    return p, y


def test_perfect_forecast_has_zero_brier_and_full_skill() -> None:
    y = np.array([0, 1, 0, 1, 1])
    assert sc.brier(y.astype(float), y) == 0.0
    assert sc.skill(0.0, 0.2) == 1.0
    assert sc.auc(y.astype(float), y) == 1.0


def test_constant_at_base_rate_has_zero_skill_against_itself() -> None:
    y = np.array([0] * 90 + [1] * 10)
    const = np.full(100, 0.1)
    bs = sc.brier(const, y)
    assert abs(bs - 0.09) < 1e-12  # p(1 - p)
    assert sc.skill(bs, bs) == 0.0


def test_murphy_identity_holds_for_binned_forecast() -> None:
    p, y = sample()
    m = sc.murphy(p, y, bins=10)
    assert abs(m["brier_binned"] - (m["reliability"] - m["resolution"] + m["uncertainty"])) < 1e-12
    # настоящий Брайер отличается от «корзинного» только остатком внутри корзин, и он мал
    assert abs(sc.brier(p, y) - m["brier_binned"] - m["remainder"]) < 1e-12
    assert abs(m["remainder"]) < 0.05 * sc.brier(p, y)


def test_well_calibrated_forecast_has_small_reliability_and_bad_one_large() -> None:
    p, y = sample(n=40_000)
    good = sc.murphy(p, y)["reliability"]
    bad = sc.murphy(np.clip(p * 4, 0, 1), y)["reliability"]  # прогноз завышен в 4 раза
    assert bad > 20 * good


def test_precision_at_n_and_calibration_table() -> None:
    p = np.array([0.9, 0.8, 0.1, 0.05, 0.7])
    y = np.array([1, 0, 0, 0, 1])
    assert sc.precision_at_n(p, y, 2) == 0.5  # топ-2: 0.9 (1) и 0.8 (0)
    assert sc.precision_at_n(p, y, 3) == 2 / 3
    table = sc.calibration_table(p, y, bins=2)
    assert list(table["n"]) == [3, 2] and table["mean_p"].is_monotonic_increasing


def test_log_loss_is_finite_at_extreme_forecasts() -> None:
    assert np.isfinite(sc.log_loss(np.array([0.0, 1.0]), np.array([1, 0])))


def test_block_bootstrap_resamples_days_and_is_reproducible() -> None:
    rng = np.random.default_rng(5)
    days = np.repeat(np.arange(60), 50)
    y = (rng.random(len(days)) < 0.05).astype(int)
    p_ref = np.full(len(days), 0.05)
    p_model = np.where(y == 1, 0.2, 0.03)  # заведомо лучше константы
    a = sc.bootstrap_brier_skill(days, p_model, p_ref, y, n_boot=200)
    b = sc.bootstrap_brier_skill(days, p_model, p_ref, y, n_boot=200)
    assert a == b and a["days"] == 60
    assert a["lo"] <= a["skill"] <= a["hi"] and a["lo"] > 0
    same = sc.bootstrap_brier_skill(days, p_ref, p_ref, y, n_boot=50)
    assert same["skill"] == 0.0 and same["lo"] == 0.0 == same["hi"]
