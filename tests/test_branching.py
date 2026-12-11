"""Измеритель «branching» на стенде: заданная матрица передачи и её ρ восстанавливаются; без передачи — ρ ≈ 0.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: первые появления порождены той же многомерной дискретной моделью Хоукса
с известными μ, A и β.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import branching as br
from measure import harness
from measure.lag_kernel import HORIZON, kernel

BETA = 0.5
LENGTH = 30


def _simulate(episodes: int, mu: np.ndarray, a: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(mu)
    g = np.concatenate([[0.0], kernel(BETA)])
    times = np.full((episodes, n), -1)
    times[np.arange(episodes), rng.integers(0, n, size=episodes)] = 0
    for t in range(1, LENGTH + 1):
        lag = t - times
        expo = np.where(
            (times >= 0) & (lag >= 1) & (lag <= HORIZON), g[np.clip(lag, 0, HORIZON)], 0.0
        )
        hazard = mu[None, :] + expo @ a
        hit = (times < 0) & (rng.random((episodes, n)) < hazard)
        times[hit] = t
    return times


MU = np.array([0.002, 0.001, 0.003, 0.0015])
A = np.array(
    [
        [0.0, 0.30, 0.10, 0.00],
        [0.05, 0.0, 0.25, 0.10],
        [0.00, 0.20, 0.0, 0.30],
        [0.20, 0.00, 0.05, 0.0],
    ]
)


def test_branching_recovers_known() -> None:
    times = _simulate(20_000, MU, A, seed=1)
    params = br.fit(br.design(times, BETA, LENGTH))
    assert params["A"] == pytest.approx(A, abs=0.03)
    assert params["mu"] == pytest.approx(MU, rel=0.25)
    assert params["rho"] == pytest.approx(br.spectral_radius(A), rel=0.08)
    small = _simulate(4_000, MU, A, seed=2)
    est = harness.get("branching").measure(br.design(small, BETA, LENGTH, np.arange(4_000) // 40))
    assert est.ci_low <= br.spectral_radius(A) <= est.ci_high
    assert est.ci_low > 0.2


def test_branching_null() -> None:
    times = _simulate(4_000, MU, np.zeros((4, 4)), seed=3)
    est = harness.get("branching").measure(br.design(times, BETA, LENGTH, np.arange(4_000) // 40))
    assert est.value < 0.05
    assert est.ci_low < 0.02  # ρ = 0 не отделён от нуля


def test_design_counts_rows_at_risk() -> None:
    times = np.array([[0, 2, -1]])
    data = br.design(times, BETA, 3)
    assert data.w.sum() == 2 + 3  # страна 1 под риском дни 1–2, страна 2 — дни 1–3
    assert data.w[data.y == 1].sum() == 1
    assert (data.x[np.arange(len(data.x)), data.target] == 0).all()
