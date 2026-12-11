"""Синхронность всплесков пары стран: одно явление появляется в A и B ближе по времени, чем случайно (R3; К11).

ADR-0002 §5, R3: синхронизация событий по временам появления (по Quian Quiroga, Kreuz, Grassberger 2002),
нулевая модель — сдвиг рядов на случайное время. Здесь события сопоставлены по явлению (QID): для каждого
явления — день первого появления в A и в B (NaN — не появилось). Мера:

    Q = #{явления с |t_A − t_B| ≤ τ} / √(n_A · n_B)

n_A, n_B — число явлений, появившихся в A и в B. Q ∈ [0, 1]; Q = 1 — каждое явление обеих стран появилось
в обеих почти одновременно. Нулевая модель — дни B сдвинуты на случайное число дней (по кругу в окне
наблюдения): у каждой страны свой ритм и свои явления сохранены, совпадение во времени разрушено.
`Estimate.null` — среднее Q по сдвигам, интервал — бутстреп по явлениям.

@invariant: явление, не появившееся в стране, в совпадения не входит (TM-5: не появилось ≠ день 0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from measure.harness import Estimate, register

#: Окно совпадения, дни: верхняя квартиль медианы лага по парам стран (`graph.pairs`, θ200, 11.12.2026:
#: медиана медиан 2, 75 % — 3). Совпадение дальше трёх дней — уже передача с лагом, а не синхронность.
TAU = 3
#: Наименьший сдвиг нуля — больше окна совпадения: иначе сдвиг оставляет совпадение совпадением.
MIN_SHIFT = 2 * TAU + 1
N_SHIFT = 500
N_BOOT = 1000
SEED = 0


@dataclass(frozen=True)
class SyncData:
    """Дни первого появления явлений в A и B (NaN — не появилось) и длина окна наблюдения в днях."""

    day_a: np.ndarray
    day_b: np.ndarray
    window: int


def q_value(day_a: np.ndarray, day_b: np.ndarray, tau: int = TAU) -> float:
    a, b = np.asarray(day_a, float), np.asarray(day_b, float)
    n_a, n_b = np.isfinite(a).sum(), np.isfinite(b).sum()
    if n_a == 0 or n_b == 0:
        return 0.0
    both = np.isfinite(a) & np.isfinite(b)
    close = (np.abs(a[both] - b[both]) <= tau).sum()
    return float(close / np.sqrt(n_a * n_b))


def shifted(day_b: np.ndarray, shift: int, window: int) -> np.ndarray:
    """Дни B, сдвинутые по кругу в окне [0, window)."""
    return np.where(np.isfinite(day_b), (day_b + shift) % window, np.nan)


@register
class EventSync:
    name: ClassVar[str] = "event_sync"
    question: ClassVar[str] = (
        "Появляется ли одно явление в A и B ближе по времени (≤ 3 дней), чем при сдвинутом времени?"
    )
    null_model: ClassVar[str] = (
        "дни B сдвинуты по кругу на случайное число дней (> 2τ): ритм и набор явлений сохранены"
    )

    def measure(self, data: SyncData) -> Estimate:
        a, b = np.asarray(data.day_a, float), np.asarray(data.day_b, float)
        value = q_value(a, b)
        rng = np.random.default_rng(SEED)
        shifts = rng.integers(MIN_SHIFT, data.window - MIN_SHIFT, size=N_SHIFT)
        null = float(np.mean([q_value(a, shifted(b, int(s), data.window)) for s in shifts]))
        n = len(a)
        boot = [q_value(a[idx], b[idx]) for idx in rng.integers(0, n, size=(N_BOOT, n))]
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=null)
