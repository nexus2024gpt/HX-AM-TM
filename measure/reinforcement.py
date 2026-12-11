"""Подкрепление из многих источников: сложное заражение против простого (R5; К11).

ADR-0002 §5, R5: растёт ли шанс появления в B, когда явление пришло из нескольких стран сразу, сильнее, чем
дают независимые попытки (Centola 2010); нулевая модель — модель с одним источником.

Строки — «цель × день под риском» с числом k источников, где явление появилось за последние 14 дней
(горизонт `lag_kernel`). **Простое заражение** (нуль): каждый источник — независимая попытка с шансом p,
поверх фона μ:

    h(k) = 1 − (1 − μ) · (1 − p)^k

μ берётся из строк k = 0, p — из строк k = 1 (одна попытка), и модель **предсказывает** риск при k ≥ 2, не
подгоняясь к нему. Мера — логарифм отношения наблюдённых появлений при k ≥ 2 к предсказанным:

    S = log( Σ_{k≥2} y / Σ_{k≥2} n · h(k) )

S > 0 — подкрепление (второй источник добавляет больше, чем независимая попытка), S < 0 — насыщение.
`Estimate.null` = 0; интервал — бутстреп по блокам (μ и p переоцениваются в каждом повторе).

Взвешивание источников по резонансу пары (R1–R4) — следующий шаг; здесь — только их число.

@invariant: строки k = 0 и k = 1 задают нуль, строки k ≥ 2 — только проверяют его
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from measure.harness import Estimate, register

N_BOOT = 1000
SEED = 0
EPS = 1e-12


@dataclass(frozen=True)
class ExposureData:
    """Сжатые строки: число источников k, появлений y, строк под риском n, блок (например, неделя)."""

    k: np.ndarray
    y: np.ndarray
    n: np.ndarray
    block: np.ndarray


def simple_model(k: np.ndarray, y: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """μ из k = 0, p из k = 1: (μ, p)."""
    k, y, n = (np.asarray(v, float) for v in (k, y, n))
    mu = y[k == 0].sum() / max(n[k == 0].sum(), EPS)
    h1 = y[k == 1].sum() / max(n[k == 1].sum(), EPS)
    p = 1 - (1 - h1) / max(1 - mu, EPS)
    return float(mu), float(max(p, 0.0))


def score(k: np.ndarray, y: np.ndarray, n: np.ndarray) -> float:
    k, y, n = (np.asarray(v, float) for v in (k, y, n))
    mu, p = simple_model(k, y, n)
    many = k >= 2
    expected = (n[many] * (1 - (1 - mu) * (1 - p) ** k[many])).sum()
    observed = y[many].sum()
    return float(np.log(max(observed, EPS) / max(expected, EPS)))


@register
class Reinforcement:
    name: ClassVar[str] = "reinforcement"
    question: ClassVar[str] = (
        "Добавляет ли второй и следующий источник больше риска, чем независимая попытка (сложное заражение)?"
    )
    null_model: ClassVar[str] = (
        "простое заражение: каждый источник — независимая попытка с шансом p из строк с одним источником, S = 0"
    )

    def measure(self, data: ExposureData) -> Estimate:
        value = score(data.k, data.y, data.n)
        ids, inverse = np.unique(data.block, return_inverse=True)
        rng = np.random.default_rng(SEED)
        k, y, n = (np.asarray(v, float) for v in (data.k, data.y, data.n))
        boot = []
        for _ in range(N_BOOT):
            w = np.bincount(rng.integers(0, len(ids), size=len(ids)), minlength=len(ids))[inverse]
            boot.append(score(k, y * w, n * w))
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=0.0)
