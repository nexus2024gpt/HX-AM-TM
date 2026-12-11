"""Измеритель «lag_kernel» на стенде: заданные фон, передача и затухание восстанавливаются; без передачи — α ≈ 0.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: лаги порождены той же дискретной моделью с известными параметрами.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import harness
from measure import lag_kernel as lk


def _simulate(n: int, mu: float, alpha: float, beta: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = mu + alpha * lk.kernel(beta)
    tau = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    for day, hazard in zip(lk.DAYS, h, strict=True):
        hit = alive & (rng.random(n) < hazard)
        tau[hit] = day
        alive &= ~hit
    return tau


def test_lag_kernel_recovers_known() -> None:
    tau = _simulate(400_000, mu=0.002, alpha=0.06, beta=0.5, seed=1)
    params = lk.fit(tau)
    assert params["alpha"] == pytest.approx(0.06, rel=0.1)
    assert params["mu"] == pytest.approx(0.002, rel=0.15)
    assert params["beta"] == pytest.approx(0.5, rel=0.2)
    assert params["median_lag"] == float(lk.DAYS[np.searchsorted(np.cumsum(lk.kernel(0.5)), 0.5)])
    small = _simulate(60_000, mu=0.002, alpha=0.06, beta=0.5, seed=2)
    est = harness.get("lag_kernel").measure(lk.LagData(small, np.arange(len(small)) // 500))
    assert est.ci_low > 0.03 and est.ci_low <= est.value <= est.ci_high


def test_lag_kernel_null() -> None:
    tau = _simulate(60_000, mu=0.003, alpha=0.0, beta=0.5, seed=3)
    params = lk.fit(tau)
    assert params["alpha"] < 0.005
    assert params["mu"] == pytest.approx(0.003, rel=0.15)
    est = harness.get("lag_kernel").measure(lk.LagData(tau, np.arange(len(tau)) // 500))
    assert est.ci_low < 0.005  # граница α = 0 не отделена от нуля


def test_kernel_is_normalized_on_horizon() -> None:
    for beta in (0.05, 0.5, 3.0):
        assert lk.kernel(beta).sum() == pytest.approx(1.0)
