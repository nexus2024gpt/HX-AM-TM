"""Измеритель «info_gain» на стенде: известный прирост восстанавливается, у шума — ноль.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: исход порождён логистической моделью с заданными коэффициентами.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import harness
from measure import info_gain as ig


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def _data(n: int, c_add: float, seed: int) -> tuple[ig.GainData, float]:
    """Исход от базового признака x и двоичной добавки u ~ Бернулли(0,5); оракульный прирост — по точным
    вероятностям: полная модель знает u, базовая — смесь по u."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    u = rng.integers(0, 2, size=n).astype(float)
    a, b = -1.0, 0.8
    p_true = _sigmoid(a + b * x + c_add * u)
    y = (rng.random(n) < p_true).astype(int)
    p_base = 0.5 * (_sigmoid(a + b * x) + _sigmoid(a + b * x + c_add))
    train = np.arange(n) < n // 2
    te = ~train
    ll_true = np.where(y[te] == 1, np.log2(p_true[te]), np.log2(1 - p_true[te]))
    ll_base = np.where(y[te] == 1, np.log2(p_base[te]), np.log2(1 - p_base[te]))
    data = ig.GainData(x[:, None], u[:, None], y, train, np.arange(n) // 200)
    return data, float((ll_true - ll_base).mean())


def test_info_gain_recovers_known() -> None:
    data, oracle = _data(60_000, c_add=1.5, seed=3)
    est = harness.get("info_gain").measure(data)
    assert oracle > 0.02
    assert est.value == pytest.approx(oracle, rel=0.15)
    assert est.ci_low > 0 and est.ci_low <= est.value <= est.ci_high


def test_info_gain_null() -> None:
    hits = 0
    for seed in range(10):
        data, oracle = _data(20_000, c_add=0.0, seed=100 + seed)
        est = harness.get("info_gain").measure(data)
        assert oracle == pytest.approx(0, abs=1e-12)
        assert abs(est.value) < 0.002
        hits += est.ci_low <= 0 <= est.ci_high
    assert hits >= 8  # интервал накрывает ноль почти всегда


def test_block_bootstrap_widens_with_dependence() -> None:
    rng = np.random.default_rng(0)
    shocks = np.repeat(rng.normal(size=50), 40)  # общий сдвиг внутри блока
    values = shocks + rng.normal(scale=0.1, size=2000)
    blocks = np.repeat(np.arange(50), 40)
    low_b, high_b = ig.block_bootstrap(values, blocks)
    low_i, high_i = ig.block_bootstrap(values, np.arange(2000))
    assert (high_b - low_b) > 3 * (high_i - low_i)
