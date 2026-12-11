"""Матрица передачи и её спектральный радиус ρ: критический режим переходов (концепция §9.3; К5, К4, К10).

Многомерная дискретная модель Хоукса для первых появлений явления в странах. Для страны-цели j, где явления
ещё нет, дневной риск появления в день t эпизода:

    h_j(t) = μ_j + Σ_i A_ij · g(t − t_i),   g — ядро задержки на 1–14 днях (`lag_kernel.kernel(β)`)

t_i — день появления в стране-источнике i; A_ij — ожидаемое число появлений в j, «переданных» одним
появлением в i (элемент матрицы ветвления); μ_j — фон цели. В отличие от попарного `lag_kernel`, источники
конкурируют за одно появление: вклад каждого делится, а не считается дважды. ρ = max |λ(A)| — спектральный
радиус: ρ < 1 — подкритический режим (каскады гаснут), ρ → 1 — критический.

Правдоподобие — бернуллиевское по строкам «эпизод × цель × день под риском», параметры — максимум
правдоподобия при μ ≥ 0, A ≥ 0, A_ii = 0 (L-BFGS-B с аналитическим градиентом). Строки с одинаковыми
(блок, цель, исход, воздействия) сжимаются в одну с весом — так данные «всех стран × всех дней» умещаются.

Выход — ρ с интервалом бутстрепа по блокам (эпизоды переставляются блоками); нулевая модель — A = 0, ρ = 0.
Матрица — `fit`. Ядро задаётся извне (β — из `lag_kernel` на обучении или с основанием): совместная
подгонка β и A здесь не делается, чтобы ρ не зависел от двух свободных форм сразу.

@invariant: A ≥ 0, диагональ A — ноль; μ ≥ 0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from measure.harness import Estimate, register
from measure.lag_kernel import HORIZON, kernel

#: Повторов бутстрепа: каждый — подгонка n + n² параметров; 200 держат 95 % границу ρ до сотых
#: (проверено на синтетике тестов: разброс границы между зёрнами < 0,01) при цене в десятки секунд.
N_BOOT = 200
SEED = 0
EPS = 1e-12


@dataclass(frozen=True)
class BranchData:
    """Сжатые строки под риском: цель, воздействия от источников (строки × n), исход, вес, блок."""

    target: np.ndarray
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    block: np.ndarray
    n: int


def design(
    times: np.ndarray, beta: float, length: int, block: np.ndarray | None = None
) -> BranchData:
    """Строки под риском из дней первых появлений.

    `times` — эпизоды × страны: день появления (0 — старт эпизода), −1 — не появилось за `length` дней.
    Страны, где явление было в день 0, — затравка, под риском не стоят. Под риском — дни 1…`length`,
    пока явления в стране нет.
    """
    times = np.asarray(times, dtype=int)
    n_ep, n = times.shape
    block = np.arange(n_ep) if block is None else np.asarray(block)
    g = np.concatenate([[0.0], kernel(beta)])  # g[lag], lag = 1..HORIZON
    frames = []
    for t in range(1, length + 1):
        lag = t - times  # эпизоды × страны
        expo = np.where(
            (times >= 0) & (lag >= 1) & (lag <= HORIZON), g[np.clip(lag, 0, HORIZON)], 0.0
        )
        at_risk = (times < 0) | (times >= t)
        ep, tgt = np.nonzero(at_risk)
        x = expo[ep]
        x[np.arange(len(ep)), tgt] = 0.0  # своя страна себе не источник
        frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(n)])
        frame["block"], frame["target"] = block[ep], tgt
        frame["y"] = (times[ep, tgt] == t).astype(int)
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    keys = ["block", "target", "y"] + [f"x{i}" for i in range(n)]
    agg = rows.groupby(keys, sort=False).size().reset_index(name="w")
    return BranchData(
        target=agg["target"].to_numpy(),
        x=agg[[f"x{i}" for i in range(n)]].to_numpy(),
        y=agg["y"].to_numpy(),
        w=agg["w"].to_numpy(dtype=float),
        block=agg["block"].to_numpy(),
        n=n,
    )


def _unpack(theta: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    return theta[:n], theta[n:].reshape(n, n)


def _neg_loglik(theta, target, x, y, w, groups, n):
    mu, a = _unpack(theta, n)
    h = mu[target] + np.einsum("ri,ri->r", x, a[:, target].T)
    h = np.clip(h, EPS, 1 - EPS)
    ll = (w * (y * np.log(h) + (1 - y) * np.log1p(-h))).sum()
    r = w * (y / h - (1 - y) / (1 - h))
    g_mu = np.bincount(target, weights=r, minlength=n)
    g_a = np.zeros((n, n))
    for j, idx in groups:
        g_a[:, j] = x[idx].T @ r[idx]
    return -ll, -np.concatenate([g_mu, g_a.ravel()])


def fit(data: BranchData, start: np.ndarray | None = None) -> dict[str, np.ndarray | float]:
    """μ (n), A (n × n) и ρ по максимуму правдоподобия."""
    n = data.n
    groups = [(j, np.flatnonzero(data.target == j)) for j in range(n)]
    events = np.bincount(data.target, weights=data.w * data.y, minlength=n)
    risk = np.bincount(data.target, weights=data.w, minlength=n)
    base = np.maximum(events / np.maximum(risk, 1), 1e-6)
    if start is None:
        start = np.concatenate([base, np.full(n * n, 0.01)])
    # Предобусловливание: μ ~ 1e-3, A ~ 1e-1 — оптимизатор идёт в единицах этих масштабов (в 10 раз меньше
    # итераций); ответ от масштаба не зависит, это только замена переменных.
    scale = np.concatenate([base, np.full(n * n, 0.1)])
    hi = np.concatenate([1.0 / base, np.full(n * n, np.inf)])
    bounds = [(0.0, h) for h in hi]
    for i in range(n):
        bounds[n + i * n + i] = (0.0, 0.0)

    def objective(z, *args):
        value, grad = _neg_loglik(z * scale, *args)
        return value, grad * scale

    best = minimize(objective, start / scale, jac=True, method="L-BFGS-B", bounds=bounds,
                    args=(data.target, data.x, data.y, data.w, groups, n),
                    options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})  # fmt: skip
    theta = best.x * scale
    mu, a = _unpack(theta, n)
    return {"mu": mu, "A": a, "rho": spectral_radius(a), "theta": theta}


def spectral_radius(a: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(a)))) if a.size else 0.0


def _reweight(data: BranchData, times_picked: np.ndarray) -> BranchData:
    """Выборка бутстрепа как веса: блок, взятый k раз, входит с весом × k; невзятые строки выпадают."""
    w = data.w * times_picked
    keep = w > 0
    return BranchData(
        data.target[keep], data.x[keep], data.y[keep], w[keep], data.block[keep], data.n
    )


@register
class Branching:
    name: ClassVar[str] = "branching"
    question: ClassVar[str] = (
        "Сколько новых появлений в среднем порождает одно появление по всей сети стран (спектральный радиус ρ)?"
    )
    null_model: ClassVar[str] = "передачи нет: A = 0, появления — только фон стран, ρ = 0"

    def measure(self, data: BranchData) -> Estimate:
        full = fit(data)
        ids, inverse = np.unique(data.block, return_inverse=True)
        rng = np.random.default_rng(SEED)
        boot = []
        for _ in range(N_BOOT):
            counts = np.bincount(rng.integers(0, len(ids), size=len(ids)), minlength=len(ids))
            sample = _reweight(data, counts[inverse])
            boot.append(fit(sample, start=full["theta"])["rho"])
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(full["rho"], float(low), float(high), null=0.0)
