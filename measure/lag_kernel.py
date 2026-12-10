"""Ядро лагов: передача против фона и характерный лаг перехода (концепция §9.3; К3, К4; ADR-0007 П1, §3).

Дискретная модель Хоукса для пар «событие источника → страна-цель» на горизонте 1–14 дней. Дневной риск
первого появления в цели на день τ после события в источнике:

    h(τ) = μ + α · g(τ),   g(τ) = (1 − e^(−β)) · e^(−β(τ − 1)) / Z,   Σ_{τ=1..14} g(τ) = 1

μ — фон цели (появление без источника), α — ожидаемое число «переданных» появлений на одно событие источника
за 14 дней (вклад передачи в коэффициент ветвления), β — скорость затухания ядра; медиана лага передачи —
по g. Правдоподобие пары: событие в день τ — h(τ)·Π_{s<τ}(1 − h(s)); нет события — Π_{s≤14}(1 − h(s)).
Параметры — максимум правдоподобия (scipy), в шкалах logit(μ), log α, log β.

Вход — массив лагов `tau` (1–14 — день появления в цели, 0 — не появилось) и блоки для интервала. Выход —
α с интервалом бутстрепа по блокам; нулевая модель — α = 0 (только фон). Доля передачи среди появлений и
медиана лага — `fit`.

@invariant: g нормировано на горизонте; α ≥ 0, 0 < μ < 1
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import minimize

from measure.harness import Estimate, register

HORIZON = 14
#: Повторов бутстрепа: каждый повтор — новая подгонка; 300 дают устойчивую до сотых границу 95 % интервала
#: при цене в секунды, а не минуты (у info_gain подгонок две, там 2000).
N_BOOT = 300
SEED = 0
DAYS = np.arange(1, HORIZON + 1)


@dataclass(frozen=True)
class LagData:
    """Лаги пар (0 — не появилось за горизонт) и блоки (например, недели события источника)."""

    tau: np.ndarray
    block: np.ndarray


def kernel(beta: float) -> np.ndarray:
    w = np.exp(-beta * (DAYS - 1))
    return w / w.sum()


def neg_loglik(theta: np.ndarray, counts: np.ndarray) -> float:
    """−log L по счётчикам: counts[0] — без появления, counts[τ] — появление в день τ."""
    mu = 1 / (1 + np.exp(-theta[0]))
    alpha, beta = np.exp(theta[1]), np.exp(theta[2])
    h = np.clip(mu + alpha * kernel(beta), 1e-12, 1 - 1e-12)
    log_surv = np.concatenate([[0.0], np.cumsum(np.log1p(-h))])  # Π_{s<τ}(1 − h(s)), τ = 1..15
    ll_event = np.log(h) + log_surv[:-1]
    ll_none = log_surv[-1]
    return -(counts[0] * ll_none + (counts[1:] * ll_event).sum())


def fit(tau: np.ndarray) -> dict[str, float]:
    """μ, α, β, медиана лага передачи и доля передачи среди появлений."""
    counts = np.bincount(np.asarray(tau, dtype=int), minlength=HORIZON + 1).astype(float)
    n = counts.sum()
    base = max(counts[1:].sum() / (n * HORIZON), 1e-6)
    start = np.array([np.log(base / (1 - base)), np.log(0.05), np.log(0.5)])
    best = minimize(neg_loglik, start, args=(counts,), method="Nelder-Mead",
                    options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})  # fmt: skip
    mu = 1 / (1 + np.exp(-best.x[0]))
    alpha, beta = float(np.exp(best.x[1])), float(np.exp(best.x[2]))
    g = kernel(beta)
    trans = alpha * g / (mu + alpha * g)
    share = float((counts[1:] * trans).sum() / max(counts[1:].sum(), 1))
    median = float(DAYS[np.searchsorted(np.cumsum(g), 0.5)])
    return {
        "mu": float(mu),
        "alpha": alpha,
        "beta": beta,
        "median_lag": median,
        "transmission_share": share,
    }


@register
class LagKernel:
    name: ClassVar[str] = "lag_kernel"
    question: ClassVar[str] = (
        "Сколько появлений в цели даёт одно событие источника сверх фона, и с каким лагом?"
    )
    null_model: ClassVar[str] = "только фон цели: α = 0, лаги распределены равномерно по горизонту"

    def measure(self, data: LagData) -> Estimate:
        value = fit(data.tau)["alpha"]
        ids, inverse = np.unique(data.block, return_inverse=True)
        members = [np.flatnonzero(inverse == k) for k in range(len(ids))]
        rng = np.random.default_rng(SEED)
        boot = []
        for _ in range(N_BOOT):
            pick = rng.integers(0, len(ids), size=len(ids))
            boot.append(fit(data.tau[np.concatenate([members[k] for k in pick])])["alpha"])
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=0.0)
