"""Измеритель «attention_sync» (R1) на стенде: общая составляющая рядов находится; без неё — у нуля суррогатов.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: log-внимание двух стран = свой недельный цикл + свой сезон и тренд +
общая (или своя) медленная составляющая AR(1) + шум.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import attention_sync as at
from measure import harness

DAYS = 1000


def _ar1(rng: np.random.Generator, phi: float = 0.9) -> np.ndarray:
    x = np.zeros(DAYS)
    eps = rng.normal(0, 1, DAYS)
    for t in range(1, DAYS):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def _pair(shared: bool, seed: int) -> at.SeriesPair:
    rng = np.random.default_rng(seed)
    t = np.arange(DAYS)
    weekday = t % 7
    common = _ar1(rng)
    own_b = common if shared else _ar1(rng)

    def series(signal: np.ndarray, phase: float) -> np.ndarray:
        week = np.array([0.0, 0.1, 0.1, 0.05, 0.0, -0.15, -0.1])[weekday]
        season = 0.3 * np.sin(2 * np.pi * t / 365 + phase) + 0.0004 * t
        return np.exp(12 + week + season + 0.1 * signal + rng.normal(0, 0.05, DAYS))

    return at.SeriesPair(series(common, 0.0), series(own_b, 1.0), weekday)


def test_attention_sync_recovers_known() -> None:
    est = harness.get("attention_sync").measure(_pair(shared=True, seed=1))
    assert est.ci_low > est.null + 0.3


def test_attention_sync_null() -> None:
    est = harness.get("attention_sync").measure(_pair(shared=False, seed=2))
    assert est.ci_low <= est.null <= est.ci_high


def test_residual_removes_week_and_season() -> None:
    t = np.arange(800)
    week = np.array([0.0, 0.2, 0.2, 0.1, 0.0, -0.3, -0.2])[t % 7]
    att = np.exp(10 + week + 0.5 * np.sin(2 * np.pi * t / 365))
    res = at.residual(att, t % 7)
    assert np.abs(res).max() < 0.05
    assert len(res) == 800 - at.SEASON_DAYS + 1


def test_surrogate_keeps_spectrum() -> None:
    x = np.random.default_rng(0).normal(size=512)
    s = at.phase_surrogate(x, np.random.default_rng(1))
    assert np.abs(np.fft.rfft(s)) == pytest.approx(np.abs(np.fft.rfft(x)), rel=1e-9, abs=1e-9)
