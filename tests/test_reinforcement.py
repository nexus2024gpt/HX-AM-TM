"""Измеритель «reinforcement» (R5) на стенде: заданное подкрепление находится; простое заражение — S ≈ 0.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: строки «цель × день» с числом источников k и появлениями по известному
закону риска — простое заражение или с добавкой за каждый источник сверх первого.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import harness
from measure import reinforcement as rf

MU, P = 0.002, 0.02


def _rows(boost: float, seed: int, weeks: int = 150) -> rf.ExposureData:
    rng = np.random.default_rng(seed)
    ks, ys, ns, blocks = [], [], [], []
    for week in range(weeks):
        for k, n in ((0, 40_000), (1, 6_000), (2, 1_500), (3, 500), (4, 200)):
            h = 1 - (1 - MU) * (1 - P) ** k
            if k >= 2:
                h *= np.exp(boost)
            ks.append(k)
            ns.append(n)
            ys.append(rng.binomial(n, h))
            blocks.append(week)
    return rf.ExposureData(np.array(ks), np.array(ys), np.array(ns), np.array(blocks))


def test_reinforcement_recovers_known() -> None:
    data = _rows(boost=np.log(1.5), seed=1)
    assert rf.score(data.k, data.y, data.n) == pytest.approx(np.log(1.5), abs=0.07)
    est = harness.get("reinforcement").measure(data)
    assert est.ci_low > 0.2


def test_reinforcement_null() -> None:
    data = _rows(boost=0.0, seed=2)
    mu, p = rf.simple_model(data.k, data.y, data.n)
    assert mu == pytest.approx(MU, rel=0.05) and p == pytest.approx(P, rel=0.1)
    est = harness.get("reinforcement").measure(data)
    assert est.ci_low <= 0.0 <= est.ci_high


def test_simple_contagion_formula() -> None:
    k = np.array([0, 1, 2])
    n = np.array([1_000_000, 1_000_000, 1_000_000])
    y = (n * (1 - (1 - MU) * (1 - P) ** k)).round()
    assert rf.score(k, y, n) == pytest.approx(0.0, abs=1e-3)
