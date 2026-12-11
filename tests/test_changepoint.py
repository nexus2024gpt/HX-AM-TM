"""Измеритель «changepoint» на стенде: заданный скачок доли находится на своём месте; без скачка — ниже порога перестановки.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: недельные исходы — биномиальные с известными долями и разбросом недель.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import changepoint as cp
from measure import harness

WEEKS = 60
TRIALS = 2_000


def _series(p_before: float, p_after: float, split: int, seed: int) -> cp.SeriesData:
    rng = np.random.default_rng(seed)
    p = np.where(np.arange(WEEKS) < split, p_before, p_after)
    p = p * rng.lognormal(0.0, 0.1, WEEKS)  # разброс недель (сверхдисперсия)
    n = np.full(WEEKS, TRIALS)
    return cp.SeriesData(k=rng.binomial(n, p), n=n)


def test_changepoint_recovers_known() -> None:
    data = _series(0.02, 0.035, split=30, seed=1)
    params = cp.fit(data)
    assert abs(params["split"] - 30) <= 2
    assert params["p_before"] == pytest.approx(0.02, rel=0.1)
    assert params["p_after"] == pytest.approx(0.035, rel=0.1)
    est = harness.get("changepoint").measure(data)
    assert est.ci_low > est.null


def test_changepoint_null() -> None:
    est = harness.get("changepoint").measure(_series(0.02, 0.02, split=30, seed=2))
    assert est.value < est.null  # скачок не сильнее перемешанного времени


def test_short_series_and_min_segment() -> None:
    with pytest.raises(ValueError):
        cp.scan(np.ones(2 * cp.MIN_SEG - 1), np.full(2 * cp.MIN_SEG - 1, 10.0))
    k = np.r_[
        np.zeros(3), np.full(WEEKS - 3, 50.0)
    ]  # скачок у самого края — место не ближе MIN_SEG
    assert cp.scan(k, np.full(WEEKS, 100.0))[1] == cp.MIN_SEG
