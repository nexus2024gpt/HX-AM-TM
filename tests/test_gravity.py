"""Измеритель «gravity» на стенде: заданный вклад общего языка восстанавливается; без вклада — ΔD у нуля перестановки.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: потоки порождены пуассоновской гравитационной моделью с известными эффектами
стран, коэффициентом расстояния и коэффициентом языка.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import gravity as gr
from measure import harness

N = 20
BETA_DIST = -1.0


def _simulate(beta_lang: float, seed: int) -> gr.GravityData:
    rng = np.random.default_rng(seed)
    origin, dest = (a.ravel() for a in np.meshgrid(np.arange(N), np.arange(N), indexing="ij"))
    keep = origin != dest
    origin, dest = origin[keep], dest[keep]
    size_o, size_d = rng.normal(1.5, 0.7, N), rng.normal(0.0, 0.7, N)
    log_dist = rng.normal(0.0, 1.0, len(origin))
    lang_of = rng.integers(0, 6, N)
    lang = (lang_of[origin] == lang_of[dest]).astype(float)
    mean = np.exp(size_o[origin] + size_d[dest] + BETA_DIST * log_dist + beta_lang * lang)
    return gr.GravityData(
        origin=origin,
        dest=dest,
        flow=rng.poisson(mean).astype(float),
        base=log_dist[:, None],
        extra=lang[:, None],
        block=np.arange(len(origin)),
    )


def test_gravity_recovers_known() -> None:
    data = _simulate(beta_lang=0.8, seed=1)
    params = gr.fit(data)
    assert params["beta_extra"][0] == pytest.approx(0.8, abs=0.1)
    assert params["beta_base"][0] == pytest.approx(BETA_DIST, abs=0.05)
    est = harness.get("gravity").measure(data)
    assert est.ci_low > est.null
    assert est.ci_low <= est.value <= est.ci_high


def test_gravity_null() -> None:
    data = _simulate(beta_lang=0.0, seed=2)
    assert abs(gr.fit(data)["beta_extra"][0]) < 0.15
    est = harness.get("gravity").measure(data)
    assert est.ci_low <= est.null  # прирост не отделён от перестановки


def test_bootstrap_drops_missing_country() -> None:
    data = _simulate(beta_lang=0.8, seed=3)
    w = (data.origin != 0).astype(float)  # страна 0 как источник не попала в выборку
    assert np.isfinite(gr.gain(data, w=w))
