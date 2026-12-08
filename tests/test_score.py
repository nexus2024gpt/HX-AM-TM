"""Меры оценки: ответы известны заранее (идеальный прогноз, константа, тождество Мёрфи, бутстреп по дням).

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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


# ---------- CRPS для лага ----------


def test_crps_of_a_point_forecast_is_the_distance_in_days() -> None:
    cdf = sc.empirical_cdf(np.array([5, 5, 5]))  # прогноз: лаг ровно 5 дней
    assert np.allclose(sc.crps_discrete(cdf, np.array([5])), 0.0)
    assert np.allclose(sc.crps_discrete(cdf, np.array([8])), 3.0)  # промах на 3 дня = 3 «ступеньки»
    assert np.allclose(sc.crps_discrete(cdf, np.array([2])), 3.0)


def test_empirical_cdf_is_monotone_and_ends_at_one() -> None:
    cdf = sc.empirical_cdf(np.array([2, 3, 3, 9]))
    assert cdf[0] == 0.0 and cdf[1] == 0.25 and cdf[2] == 0.75 and cdf[-1] == 1.0
    assert np.all(np.diff(cdf) >= 0)


def test_empirical_cdf_rejects_lags_outside_support() -> None:
    import pytest

    with pytest.raises(ValueError):
        sc.empirical_cdf(np.array([0, 3]))
    with pytest.raises(ValueError):
        sc.empirical_cdf(np.array([sc.TAU_SUPPORT + 1]))


def test_pair_specific_lag_distribution_beats_pooled_when_pairs_differ() -> None:
    rng = np.random.default_rng(1)

    def draw(a: str, b: str, centre: int, n: int) -> pd.DataFrame:
        tau = np.clip(rng.normal(centre, 1.0, n).round(), 1, 16).astype(int)
        return pd.DataFrame({"a": a, "b": b, "tau": tau})

    train = pd.concat([draw("US", "GB", 3, 200), draw("BE", "UA", 9, 200), draw("DE", "FR", 5, 10)])
    test = pd.concat([draw("US", "GB", 3, 100), draw("BE", "UA", 9, 100), draw("DE", "FR", 5, 5)])
    r = sc.crps_tau(train, test)
    assert r["skill"] > 0.3 and r["pairs_with_own_cdf"] == 2  # у DE → FR всего 10 строк < MIN_PAIR


def test_crps_skill_is_zero_when_all_pairs_share_the_pooled_distribution() -> None:
    rng = np.random.default_rng(2)
    tau = rng.integers(2, 10, 400)
    df = pd.DataFrame({"a": "US", "b": "GB", "tau": tau})
    r = sc.crps_tau(df, df.iloc[:100])
    assert abs(r["skill"]) < 1e-12  # единственная пара совпадает с общим распределением


def test_skill_with_a_perfect_reference_does_not_divide_by_zero() -> None:
    assert sc.skill(0.0, 0.0) == 0.0
    assert sc.skill(0.1, 0.0) == float("-inf")


# ---------- константа задним числом и блоки бутстрепа ----------


def test_hindsight_constant_skill_known_answers() -> None:
    y = np.array([0] * 90 + [1] * 10)
    const = np.full(100, 0.1)
    h = sc.hindsight_constant_skill(const, y)
    assert h["rate"] == 0.1 and abs(h["brier_hindsight"] - 0.09) < 1e-12
    assert abs(h["skill"]) < 1e-12  # константа, равная частоте периода, против себя — ноль
    perfect = sc.hindsight_constant_skill(y.astype(float), y)
    assert perfect["skill"] == 1.0 and perfect["brier_model"] == 0.0


def test_hindsight_constant_is_harder_than_a_miscalibrated_constant() -> None:
    y = np.array([0] * 95 + [1] * 5)
    p_model = np.where(y == 1, 0.2, 0.04)  # различает исходы, но калибровка смещена
    off = np.full(100, 0.10)  # константа с неверным уровнем
    ref_off = sc.skill(sc.brier(p_model, y), sc.brier(off, y))
    ref_hind = sc.hindsight_constant_skill(p_model, y)["skill"]
    assert ref_hind < ref_off  # против константы «в точку» выиграть труднее


def test_weekly_blocks_are_wider_than_daily_on_autocorrelated_waves() -> None:
    # волны длятся неделями; модель выигрывает только в волнах (в тишине совпадает с базой), поэтому скилл
    # зависит от числа волновых недель в выборке — блоки по дням этой зависимости не видят
    rng = np.random.default_rng(3)
    n_weeks, per_day = 24, 40
    wave = np.repeat(rng.random(n_weeks) < 0.35, 7)
    days = np.repeat(pd.date_range("2025-01-01", periods=n_weeks * 7, freq="D").to_numpy(), per_day)
    in_wave = np.repeat(wave, per_day)
    y = (rng.random(len(days)) < np.where(in_wave, 0.30, 0.05)).astype(int)
    p_ref = np.full(len(days), 0.05)
    p_model = np.where(in_wave, 0.30, 0.05)
    daily = sc.bootstrap_brier_skill(days, p_model, p_ref, y, n_boot=400)
    weekly = sc.bootstrap_brier_skill(days, p_model, p_ref, y, n_boot=400, block_days=7)
    assert abs(daily["skill"] - weekly["skill"]) < 1e-12  # точечная оценка не зависит от блока
    assert weekly["days"] == n_weeks and daily["days"] == n_weeks * 7
    assert (weekly["hi"] - weekly["lo"]) > 1.3 * (daily["hi"] - daily["lo"])


def test_block_days_one_reproduces_the_default() -> None:
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(30), 20)
    y = (rng.random(len(days)) < 0.1).astype(int)
    a = sc.bootstrap_brier_skill(days, np.full(len(y), 0.09), np.full(len(y), 0.12), y, n_boot=100)
    b = sc.bootstrap_brier_skill(
        days, np.full(len(y), 0.09), np.full(len(y), 0.12), y, n_boot=100, block_days=1
    )
    assert a == b
