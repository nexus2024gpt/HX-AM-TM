"""Согласие сигнатур тренда: одинакова ли форма тренда в двух измерениях сильнее, чем у случайных пар (КМ1; концепция §2, §7).

Сигнатура — безразмерная форма: кривая внимания явления после события, `log(1 + просмотры)` по дням 0…L−1,
приведённая к единичной длине. От размера страны и источника она не зависит: важно, как внимание растёт и
спадает, а не сколько его.

Вход — две матрицы форм одного набора трендов, измеренных двумя способами (две страны, два периода, источники
A и B на пересечении): строка i в обеих — один тренд. Мера:

    согласие = mean_i cos(P1_i, P2_i) − mean_{i≠j} cos(P1_i, P2_j)

Первое слагаемое — сходство форм одного тренда, второе — сходство случайных пар (нулевая модель: перестановка
трендов), считается точно по всем парам, без выборки. Согласие выше нуля значит, что форма — свойство тренда, а не
источника; это ворота измерителя мутации (КМ1): без них «сдвиг сигнатуры» неотличим от шума измерения.
Интервал — бутстреп по трендам (блоки — тренды или их группы).

@invariant: формы приводятся к единичной длине; нулевое слагаемое — по всем парам i ≠ j
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from measure.harness import Estimate, register

N_BOOT = 2000
SEED = 0


@dataclass(frozen=True)
class SignatureData:
    """Формы трендов в двух измерениях (n × L) и блоки для интервала (по умолчанию — сами тренды)."""

    first: np.ndarray
    second: np.ndarray
    block: np.ndarray | None = None


def shape(views: np.ndarray) -> np.ndarray:
    """Форма кривой: log(1 + просмотры) по дням, единичная длина; нулевая кривая остаётся нулевой."""
    logged = np.log1p(np.asarray(views, dtype=float))
    norm = np.linalg.norm(logged, axis=-1, keepdims=True)
    return np.divide(logged, norm, out=np.zeros_like(logged), where=norm > 0)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Согласие по формам единичной длины (`shape`): сходство своих пар минус сходство чужих."""
    n = len(a)
    if n < 2:
        raise ValueError("согласие считается по двум трендам и больше")
    same = np.einsum("ij,ij->i", a, b)
    cross = (a.sum(axis=0) @ b.sum(axis=0) - same.sum()) / (n * (n - 1))
    return float(same.mean() - cross)


@register
class Signature:
    name: ClassVar[str] = "signature"
    question: ClassVar[str] = (
        "Совпадает ли форма тренда в двух измерениях сильнее, чем у случайных пар трендов?"
    )
    null_model: ClassVar[str] = "перестановка трендов: согласие 0"

    def measure(self, data: SignatureData) -> Estimate:
        a, b = shape(data.first), shape(data.second)
        value = agreement(a, b)
        blocks = np.arange(len(a)) if data.block is None else data.block
        ids, inverse = np.unique(blocks, return_inverse=True)
        members = [np.flatnonzero(inverse == k) for k in range(len(ids))]
        rng = np.random.default_rng(SEED)
        boot = []
        for _ in range(N_BOOT):
            pick = np.concatenate([members[k] for k in rng.integers(0, len(ids), size=len(ids))])
            boot.append(agreement(a[pick], b[pick]))
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=0.0)
