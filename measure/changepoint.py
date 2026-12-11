"""Точка смены режима переходов: скачок доли передачи во времени сверх перемешанного времени (концепция §13.1; К10).

Ряд по периодам (неделям): k_t — исходов (переходов, появлений), n_t — испытаний (событий источника под
риском). Модель — одна точка смены: доля p₁ до периода s и p₂ с него, против одной доли на весь ряд.
Статистика — максимум по s отношения правдоподобий (биномиальное, лог):

    LLR(s) = ℓ(p₁; 0…s−1) + ℓ(p₂; s…T−1) − ℓ(p; 0…T−1),   оба отрезка ≥ `MIN_SEG` периодов

Нулевая модель — **перемешанное время**: периоды переставлены, связь доли со временем разорвана, а разброс
периодов (сверхдисперсия) сохранён. `Estimate.null` — 95-й процентиль max LLR по перестановкам (порог: выше
него скачок не объясняется разбросом недель). Интервал значения — бутстреп по периодам внутри каждого
отрезка найденной модели (разброс недель сохраняется, место смены — нет). Место и доли — `fit`.

@invariant: оба отрезка не короче `MIN_SEG`; перестановка сохраняет набор (k_t, n_t)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from measure.harness import Estimate, register

#: Наименьший отрезок — 8 недель: короче него доля отрезка из ~10³ событий в неделю держит меньше двух месяцев
#: календаря, и скачок неотличим от праздника или турнира (сезонность — не смена режима).
MIN_SEG = 8
N_PERM = 500
N_BOOT = 500
SEED = 0
EPS = 1e-12


@dataclass(frozen=True)
class SeriesData:
    """Исходы и испытания по периодам, по порядку времени."""

    k: np.ndarray
    n: np.ndarray


def _ll(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Биномиальное лог-правдоподобие (без константы) отрезков с суммами k, n при p = k / n."""
    p = np.clip(k / np.maximum(n, EPS), EPS, 1 - EPS)
    return k * np.log(p) + (n - k) * np.log1p(-p)


def scan(k: np.ndarray, n: np.ndarray) -> tuple[float, int]:
    """(max LLR, место смены s) по всем допустимым s."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    t = len(k)
    if t < 2 * MIN_SEG:
        raise ValueError(f"ряд короче {2 * MIN_SEG} периодов")
    ck, cn = np.cumsum(k), np.cumsum(n)
    s = np.arange(MIN_SEG, t - MIN_SEG + 1)
    left = _ll(ck[s - 1], cn[s - 1])
    right = _ll(ck[-1] - ck[s - 1], cn[-1] - cn[s - 1])
    llr = left + right - _ll(ck[-1], cn[-1])
    best = int(np.argmax(llr))
    return float(llr[best]), int(s[best])


def fit(data: SeriesData) -> dict[str, float]:
    """Место смены, доли до и после, max LLR."""
    llr, s = scan(data.k, data.n)
    k, n = np.asarray(data.k, float), np.asarray(data.n, float)
    return {
        "llr": llr,
        "split": s,
        "p_before": float(k[:s].sum() / n[:s].sum()),
        "p_after": float(k[s:].sum() / n[s:].sum()),
    }


@register
class Changepoint:
    name: ClassVar[str] = "changepoint"
    question: ClassVar[str] = (
        "Меняется ли доля передачи скачком во времени сильнее, чем при перемешанных неделях?"
    )
    null_model: ClassVar[str] = (
        "перемешанное время: недели переставлены, разброс недель сохранён; порог — 95-й процентиль max LLR"
    )

    def measure(self, data: SeriesData) -> Estimate:
        k, n = np.asarray(data.k, float), np.asarray(data.n, float)
        value, s = scan(k, n)
        rng = np.random.default_rng(SEED)
        perm = []
        for _ in range(N_PERM):
            order = rng.permutation(len(k))
            perm.append(scan(k[order], n[order])[0])
        boot = []
        for _ in range(N_BOOT):
            a = rng.integers(0, s, size=s)
            b = rng.integers(s, len(k), size=len(k) - s)
            idx = np.concatenate([a, b])
            boot.append(scan(k[idx], n[idx])[0])
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=float(np.percentile(perm, 95)))
