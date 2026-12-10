"""Измеритель «signature» на стенде: согласие растёт с долей трендов с общей формой; без общей формы — ноль.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: кривые внимания порождены из заданных форм и шума.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import harness
from measure import signature as sg

L = 14


def _curves(n: int, shared: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Две «страны»: у доли `shared` трендов форма общая (свой пик и спад), у остальных — независимая."""
    rng = np.random.default_rng(seed)
    days = np.arange(L)

    def curve(peak: np.ndarray, decay: np.ndarray, scale: np.ndarray) -> np.ndarray:
        return scale[:, None] * np.exp(-decay[:, None] * np.abs(days[None, :] - peak[:, None]))

    peak, decay = rng.integers(0, L, n), rng.uniform(0.1, 1.5, n)
    first = curve(peak, decay, rng.uniform(100, 10_000, n))
    keep = rng.random(n) < shared
    peak2 = np.where(keep, peak, rng.integers(0, L, n))
    decay2 = np.where(keep, decay, rng.uniform(0.1, 1.5, n))
    second = curve(peak2, decay2, rng.uniform(100, 100_000, n))  # другой масштаб — форма та же
    return first, second


def test_signature_recovers_known() -> None:
    full = harness.get("signature").measure(sg.SignatureData(*_curves(4000, 1.0, seed=1)))
    half = harness.get("signature").measure(sg.SignatureData(*_curves(4000, 0.5, seed=2)))
    assert full.value > 0.05 and full.ci_low > 0
    # согласие линейно по доле трендов с общей формой
    assert half.value == pytest.approx(0.5 * full.value, rel=0.15)


def test_signature_null() -> None:
    est = harness.get("signature").measure(sg.SignatureData(*_curves(4000, 0.0, seed=3)))
    assert abs(est.value) < 0.01 and est.ci_low <= 0 <= est.ci_high


def test_shape_ignores_scale() -> None:
    curve = np.array([[0, 10, 100, 50, 5]], dtype=float)
    np.testing.assert_allclose(np.linalg.norm(sg.shape(curve)), 1.0)
    np.testing.assert_allclose(sg.shape(np.zeros((1, 5))), 0.0)


def test_agreement_needs_two_trends() -> None:
    with pytest.raises(ValueError):
        sg.agreement(np.ones((1, 3)), np.ones((1, 3)))
