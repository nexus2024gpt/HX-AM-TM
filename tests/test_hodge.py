"""Измеритель «hodge» на стенде: известный ответ восстанавливается, у данных без структуры — ответ нулевой модели.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: потоки построены из заданных высот и циклов.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import harness, hodge


def _flows_from_net(net: np.ndarray) -> np.ndarray:
    """Матрица переходов, чей чистый поток равен `net` (антисимметричному)."""
    return np.maximum(net, 0.0)


def _gradient_net(heights: np.ndarray) -> np.ndarray:
    return heights[None, :] - heights[:, None]  # net[i, j] = s_j - s_i


def test_hodge_recovers_known() -> None:
    heights = np.array([0.0, 3.0, 1.0, 7.0, 2.0])
    # чистая иерархия: циркуляции нет
    assert hodge.cyclic_share(_flows_from_net(_gradient_net(heights))) == pytest.approx(
        0, abs=1e-12
    )

    # чистый цикл 0 → 1 → 2 → 0: циркуляция — всё
    cycle = np.zeros((3, 3))
    cycle[0, 1] = cycle[1, 2] = cycle[2, 0] = 1.0
    assert hodge.cyclic_share(cycle) == pytest.approx(1.0)

    # смесь на полном графе: цикл ортогонален градиентам, доля известна заранее
    net = _gradient_net(np.array([0.0, 1.0, 2.0, 4.0]))
    c = np.zeros((4, 4))
    c[0, 1] = c[1, 2] = c[2, 0] = 1.5
    c = c - c.T
    full = net + c
    grad_energy = sum(net[i, j] ** 2 for i in range(4) for j in range(i + 1, 4))
    cyc_energy = 3 * 1.5**2
    expected = cyc_energy / (grad_energy + cyc_energy)
    assert hodge.cyclic_share(_flows_from_net(full)) == pytest.approx(expected)

    # через стенд: одинаковые периоды — интервал схлопывается в точку
    periods = np.stack([_flows_from_net(full)] * 8)
    est = harness.get("hodge").measure(periods)
    assert est.value == pytest.approx(expected)
    assert est.ci_low == pytest.approx(expected) and est.ci_high == pytest.approx(expected)


def test_hodge_null() -> None:
    n = 7
    rng = np.random.default_rng(1)
    shares = []
    for _ in range(2000):
        noise = rng.normal(size=(n, n))
        net = np.triu(noise, 1) - np.triu(noise, 1).T
        shares.append(hodge.cyclic_share(_flows_from_net(net)))
    expected = hodge.null_share(n, n * (n - 1) // 2)  # 1 − 6/21
    assert np.mean(shares) == pytest.approx(expected, abs=0.01)

    periods = rng.poisson(5.0, size=(26, n, n)).astype(float)
    est = harness.get("hodge").measure(periods)
    assert est.null == pytest.approx(expected)
    assert est.ci_low <= est.value <= est.ci_high


def test_registry_refuses_measurer_without_null_model() -> None:
    class Bad:
        name = "bad"
        question = "?"
        null_model = ""

    with pytest.raises(TypeError):
        harness.register(Bad)
    with pytest.raises(KeyError):
        harness.get("bad")
