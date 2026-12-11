"""Резонанс интересов пары стран: смотрят ли A и B на одни и те же явления (R2; К11).

ADR-0002 §5, R2: корреляция и косинус векторов внимания по QID в окне (аналог `ResonanceMatcher` HX-AM),
нулевая модель — перестановка меток QID в одной из стран. Вектор страны — внимание к каждому явлению за окно
(просмотры или дни присутствия; что именно — решает вызывающий и пишет в протокол). Векторы берутся в
логарифме (`log1p`): иначе меру держат два-три мировых хита, и она говорит о них, а не о сходстве интересов.

Мера — **центрированный косинус** (корреляция Пирсона log-внимания по явлениям, бывшим хотя бы в одной
стране). Он различает лучше простого косинуса: на синтетике тестов 11.12.2026 разрыв «общие интересы против
перестановки» — 0,15 у центрированного и 0,05 у простого. Нуль меры **не ноль**: явление, бывшее только в
одной стране, даёт пару «внимание — ноль», и при перестановке мера отрицательна (там же: −0,31). Поэтому
вывод — только против `Estimate.null`, а не против нуля.

Нулевая модель — QID страны B переставлены: распределение внимания каждой страны сохранено, связь «какое
явление» разорвана. `Estimate.null` — средняя мера по перестановкам; интервал — бутстреп по явлениям.

Оговорка ADR-0002 §5: R2 — это «сходство интересов», которое Shalizi и Thomas называют неотличимым от
заражения; поэтому R2 — мера резонанса, а не довод о передаче.

@invariant: явление без внимания в обеих странах не входит (нули обеих стран не создают сходства)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from measure.harness import Estimate, register

N_PERM = 500
N_BOOT = 1000
SEED = 0


@dataclass(frozen=True)
class InterestData:
    """Внимание A и B к каждому явлению за окно (≥ 0; 0 — явления в стране не было)."""

    att_a: np.ndarray
    att_b: np.ndarray


def overlap(att_a: np.ndarray, att_b: np.ndarray) -> float:
    """Центрированный косинус log-внимания по явлениям, бывшим хотя бы в одной стране."""
    a, b = np.log1p(np.asarray(att_a, float)), np.log1p(np.asarray(att_b, float))
    keep = (a > 0) | (b > 0)
    a, b = a[keep] - a[keep].mean(), b[keep] - b[keep].mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else 0.0


@register
class InterestOverlap:
    name: ClassVar[str] = "interest_overlap"
    question: ClassVar[str] = (
        "Совпадает ли, на какие явления смотрят A и B, сильнее, чем при перемешанных явлениях?"
    )
    null_model: ClassVar[str] = (
        "QID страны B переставлены: распределение внимания сохранено, связь с явлением разорвана"
    )

    def measure(self, data: InterestData) -> Estimate:
        a, b = np.asarray(data.att_a, float), np.asarray(data.att_b, float)
        value = overlap(a, b)
        rng = np.random.default_rng(SEED)
        null = float(np.mean([overlap(a, b[rng.permutation(len(b))]) for _ in range(N_PERM)]))
        n = len(a)
        boot = [overlap(a[idx], b[idx]) for idx in rng.integers(0, n, size=(N_BOOT, n))]
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=null)
