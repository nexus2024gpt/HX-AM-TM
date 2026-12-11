"""Измеритель «interest_overlap» (R2) на стенде: общие интересы находятся; независимые — у нуля перестановки.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: внимание двух стран к явлениям — из общей «популярности» явления или
независимо; хвосты тяжёлые (логнормальные), часть явлений в стране отсутствует.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import harness
from measure import interest_overlap as io

N = 3000


def _attention(shared: bool, seed: int) -> io.InterestData:
    rng = np.random.default_rng(seed)
    pop = rng.normal(0, 1.5, N)
    base_b = pop if shared else rng.normal(0, 1.5, N)
    a = np.exp(5 + pop + rng.normal(0, 0.5, N))
    b = np.exp(5 + base_b + rng.normal(0, 0.5, N))
    a[rng.random(N) < 0.4] = 0.0
    b[rng.random(N) < 0.4] = 0.0
    return io.InterestData(a, b)


def test_interest_overlap_recovers_known() -> None:
    est = harness.get("interest_overlap").measure(_attention(shared=True, seed=1))
    assert est.ci_low > est.null + 0.1


def test_interest_overlap_null() -> None:
    est = harness.get("interest_overlap").measure(_attention(shared=False, seed=2))
    assert est.ci_low <= est.null <= est.ci_high


def test_identical_and_opposite() -> None:
    v = np.array([10.0, 100.0, 0.0, 3.0])
    assert io.overlap(v, v) == pytest.approx(1.0)
    assert io.overlap(np.array([5.0, 0.0]), np.array([0.0, 5.0])) == pytest.approx(-1.0)
