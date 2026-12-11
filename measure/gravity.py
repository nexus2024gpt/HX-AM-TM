"""Гравитационная модель PPML: культура и язык сверх размера стран (концепция §9.3; К6; база сравнения К9, К13, К17).

Поток по паре стран F_ab (число переходов a → b, или общих явлений) — пуассоновская регрессия (PPML,
Santos Silva — Tenreyro) с фиксированными эффектами источника и цели:

    E[F_ab] = exp(o_a + d_b + β_base · X_ab + β_extra · Z_ab)

o_a, d_b держат «размер» стран (сколько явлений страна отдаёт и принимает), X_ab — база (например, логарифм
расстояния), Z_ab — проверяемые переменные (общий язык, культурная близость, доступ). Объяснённая доля —
доля девиации: D = 1 − dev(модель) / dev(только константа).

Выход — прирост ΔD = D(база + Z) − D(база) с интервалом бутстрепа по блокам. Прирост в выборке не
меньше нуля при любой Z, поэтому нулевая модель — не ноль, а средний прирост при Z, переставленной между
парами (связь Z с потоком разорвана, распределение Z сохранено): `Estimate.null`. Коэффициенты — `fit`.

@invariant: эффекты стран входят в обе модели — ΔD меряет только Z сверх размера и базы
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import statsmodels.api as sm

from measure.harness import Estimate, register

#: Повторов бутстрепа и перестановок: подгонка — доли секунды на 2 000 пар; 200 держат границу 95 %
#: интервала ΔD до третьего знака (как у branching).
N_BOOT = 200
N_PERM = 200
SEED = 0


@dataclass(frozen=True)
class GravityData:
    """Пары: источник, цель (индексы стран), поток, база X (пары × k), проверяемые Z (пары × m), блок."""

    origin: np.ndarray
    dest: np.ndarray
    flow: np.ndarray
    base: np.ndarray
    extra: np.ndarray
    block: np.ndarray


def _effects(origin: np.ndarray, dest: np.ndarray) -> np.ndarray:
    """Фиксированные эффекты источника и цели (первая цель — опорная, чтобы не было вырожденности)."""
    no, nd = origin.max() + 1, dest.max() + 1
    eff = np.zeros((len(origin), no + nd - 1))
    eff[np.arange(len(origin)), origin] = 1.0
    has = dest > 0
    eff[np.flatnonzero(has), no + dest[has] - 1] = 1.0
    return eff


def _deviance_share(y: np.ndarray, design: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
    # страна, не попавшая в выборку бутстрепа, даёт пустой столбец эффекта — он выбрасывается (иначе вырождение)
    rows = w > 0
    y, design, w = y[rows], design[rows], w[rows]
    design = design[:, (design != 0).any(axis=0)]
    res = sm.GLM(y, design, family=sm.families.Poisson(), freq_weights=w).fit(
        method="newton", maxiter=200, tol=1e-10
    )
    null = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Poisson(), freq_weights=w).fit()
    return 1.0 - res.deviance / null.deviance, np.asarray(res.params)


def gain(data: GravityData, extra: np.ndarray | None = None, w: np.ndarray | None = None) -> float:
    """ΔD для данных (Z можно подменить — для перестановки; веса — для бутстрепа)."""
    z = data.extra if extra is None else extra
    w = np.ones(len(data.flow)) if w is None else w
    eff = _effects(data.origin, data.dest)
    base, _ = _deviance_share(data.flow, np.column_stack([eff, data.base]), w)
    full, _ = _deviance_share(data.flow, np.column_stack([eff, data.base, z]), w)
    return float(full - base)


def fit(data: GravityData) -> dict[str, np.ndarray | float]:
    """Коэффициенты базы и Z в полной модели, доли девиации обеих моделей."""
    w = np.ones(len(data.flow))
    eff = _effects(data.origin, data.dest)
    d_base, _ = _deviance_share(data.flow, np.column_stack([eff, data.base]), w)
    d_full, params = _deviance_share(data.flow, np.column_stack([eff, data.base, data.extra]), w)
    k = data.base.shape[1]
    tail = params[eff.shape[1] :]
    return {"beta_base": tail[:k], "beta_extra": tail[k:], "d_base": d_base, "d_full": d_full}


@register
class Gravity:
    name: ClassVar[str] = "gravity"
    question: ClassVar[str] = (
        "Насколько культура и язык объясняют потоки между странами сверх их размера и расстояния (ΔD PPML)?"
    )
    null_model: ClassVar[str] = (
        "проверяемые переменные переставлены между парами: связи с потоком нет, прирост — только за счёт "
        "лишних параметров"
    )

    def measure(self, data: GravityData) -> Estimate:
        value = gain(data)
        rng = np.random.default_rng(SEED)
        null = float(np.mean([gain(data, extra=data.extra[rng.permutation(len(data.flow))])
                              for _ in range(N_PERM)]))  # fmt: skip
        ids, inverse = np.unique(data.block, return_inverse=True)
        boot = []
        for _ in range(N_BOOT):
            counts = np.bincount(rng.integers(0, len(ids), size=len(ids)), minlength=len(ids))
            boot.append(gain(data, w=counts[inverse].astype(float)))
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=null)
