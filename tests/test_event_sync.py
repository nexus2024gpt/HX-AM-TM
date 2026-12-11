"""Измеритель «event_sync» (R3) на стенде: заданная доля синхронных появлений находится; без связи — у нуля сдвигов.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: дни появления явлений в двух странах с известной долей общих синхронных.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import event_sync as es
from measure import harness

WINDOW = 1000


def _days(n: int, share_sync: float, seed: int) -> es.SyncData:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, WINDOW, n).astype(float)
    b = rng.integers(0, WINDOW, n).astype(float)  # без связи — независимые дни
    sync = rng.random(n) < share_sync
    b[sync] = np.clip(a[sync] + rng.integers(-es.TAU, es.TAU + 1, sync.sum()), 0, WINDOW - 1)
    a[rng.random(n) < 0.3] = np.nan  # часть явлений не появилась в A
    b[rng.random(n) < 0.3] = np.nan
    return es.SyncData(a, b, WINDOW)


def test_event_sync_recovers_known() -> None:
    data = _days(4000, share_sync=0.4, seed=1)
    # ожидание: 0,4 · P(есть в обеих) = 0,4 · 0,49 доли от n при n_A ≈ n_B ≈ 0,7 n → 0,196 / 0,7 = 0,28
    assert es.q_value(data.day_a, data.day_b) == pytest.approx(0.28, abs=0.03)
    est = harness.get("event_sync").measure(data)
    assert est.ci_low > est.null + 0.1


def test_event_sync_null() -> None:
    est = harness.get("event_sync").measure(_days(4000, share_sync=0.0, seed=2))
    assert est.ci_low <= est.null <= est.ci_high


def test_not_appeared_is_not_day_zero() -> None:
    a = np.array([0.0, np.nan])
    b = np.array([np.nan, 0.0])
    assert es.q_value(a, b) == 0.0
