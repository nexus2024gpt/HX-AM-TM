"""Измеритель «direction» (К2) на стенде: передача A → B находится со знаком; общая причина без направления — S ≈ 0.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: дни появления явлений в двух странах — передача A → B с ядром лагов
`lag_kernel`, или общий толчок, после которого обе страны появляются с одинаковым распределением задержек.
"""

from __future__ import annotations

import numpy as np

from measure import direction as dr
from measure import harness
from measure import lag_kernel as lk

WINDOW = 1000


def _transmission(n: int, alpha: float, seed: int) -> dr.PairDays:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, WINDOW - 20, n).astype(float)
    b = np.full(n, np.nan)
    hit = rng.random(n) < alpha
    lag = rng.choice(lk.DAYS, size=n, p=lk.kernel(0.5))
    b[hit] = a[hit] + lag[hit]
    background = ~hit & (rng.random(n) < 0.3)  # фон B без связи с A
    b[background] = rng.integers(0, WINDOW, background.sum())
    return dr.PairDays(a, b, WINDOW)


def _common_cause(n: int, seed: int) -> dr.PairDays:
    rng = np.random.default_rng(seed)
    shock = rng.integers(0, WINDOW - 20, n).astype(float)
    a = shock + rng.integers(0, 8, n)
    b = shock + rng.integers(0, 8, n)
    a[rng.random(n) < 0.3] = np.nan
    b[rng.random(n) < 0.3] = np.nan
    return dr.PairDays(a, b, WINDOW)


def test_direction_recovers_known() -> None:
    data = _transmission(4000, alpha=0.3, seed=1)
    est = harness.get("direction").measure(data)
    assert est.ci_low > 0.1
    rev = harness.get("direction").measure(dr.PairDays(data.day_b, data.day_a, WINDOW))
    assert rev.ci_high < -0.1  # переставленные страны — тот же коридор с обратным знаком


def test_direction_null() -> None:
    est = harness.get("direction").measure(_common_cause(4000, seed=2))
    assert est.ci_low <= 0.0 <= est.ci_high


def test_lags_skip_targets_already_reached() -> None:
    src = np.array([10.0, 10.0, 10.0, np.nan])
    dst = np.array([12.0, 5.0, np.nan, 3.0])
    assert dr.lags(src, dst).tolist() == [2, 0]  # второе — цель раньше источника, не под риском
