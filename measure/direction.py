"""Направленность коридора: передача A → B сильнее B → A сверх плацебо перевёрнутого времени (К2; концепция §13.1).

К2: «α_AB − α_BA сверх плацебо перевёрнутого времени; утверждается предсказательная направленность, не
причина». Плацебо — как в Грейнджер-причинности с обращённым временем (Haufe et al. 2013; Winkler et al. 2016):
направленность, порождённая самим порядком событий, при обращении времени меняет знак; направленность,
порождённая неравной наблюдаемостью (у одной страны выше фон, другая видна дольше, окно обрезано с одного
края), знака не меняет. Мера:

    D     = α_AB − α_BA           на исходных днях
    D_rev = α_AB − α_BA           на днях t' = W − 1 − t (время обращено)
    S     = (D − D_rev) / 2

α — передача ядра лагов `lag_kernel` (1–14 дней): для каждого явления, появившегося в источнике, лаг
появления в цели (0 — не появилось за горизонт); явления, уже бывшие в цели раньше источника, не под риском.
`Estimate.null` = 0 (направления нет); интервал — бутстреп по явлениям.

@invariant: явление, не появившееся в стране, не имеет дня (NaN), а не день 0 (TM-5)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from measure import lag_kernel as lk
from measure.harness import Estimate, register

#: Повторов бутстрепа: каждый — четыре подгонки ядра; 300 — как у `lag_kernel`.
N_BOOT = 300
SEED = 0


@dataclass(frozen=True)
class PairDays:
    """Дни первого появления явлений в A и B (NaN — не появилось) и длина окна W."""

    day_a: np.ndarray
    day_b: np.ndarray
    window: int


def lags(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Лаги «источник → цель» для явлений, появившихся в источнике, пока цель под риском (0 — не дошло)."""
    s, d = np.asarray(src, float), np.asarray(dst, float)
    at_risk = np.isfinite(s) & ~(np.isfinite(d) & (d <= s))
    gap = d[at_risk] - s[at_risk]
    hit = np.isfinite(gap) & (gap >= 1) & (gap <= lk.HORIZON)
    return np.where(hit, gap, 0).astype(int)


def asymmetry(day_a: np.ndarray, day_b: np.ndarray) -> float:
    return lk.fit(lags(day_a, day_b))["alpha"] - lk.fit(lags(day_b, day_a))["alpha"]


def score(day_a: np.ndarray, day_b: np.ndarray, window: int) -> float:
    rev_a, rev_b = window - 1 - np.asarray(day_a, float), window - 1 - np.asarray(day_b, float)
    return (asymmetry(day_a, day_b) - asymmetry(rev_a, rev_b)) / 2


@register
class Direction:
    name: ClassVar[str] = "direction"
    question: ClassVar[str] = (
        "Передаёт ли A в B больше, чем B в A, сверх плацебо перевёрнутого времени?"
    )
    null_model: ClassVar[str] = (
        "направления нет: S = 0 (асимметрия наблюдаемости вычтена плацебо обращённого времени)"
    )

    def measure(self, data: PairDays) -> Estimate:
        a, b = np.asarray(data.day_a, float), np.asarray(data.day_b, float)
        value = score(a, b, data.window)
        rng = np.random.default_rng(SEED)
        n = len(a)
        boot = [score(a[idx], b[idx], data.window) for idx in rng.integers(0, n, size=(N_BOOT, n))]
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=0.0)
