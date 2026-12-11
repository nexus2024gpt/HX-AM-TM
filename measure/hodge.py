"""Разложение Ходжа потоков между странами: доля циркуляции сверх иерархии (концепция §8.1, К9; ADR-0007 §3).

Вход — направленные потоки за периоды: массив `(T, n, n)`, где `F[t, i, j]` — переходы i → j за период t
(не обязательно антисимметричный: берётся чистый поток `F - Fᵀ`). Рёбра — пары, между которыми за все
периоды был хоть один переход.

Чистый поток f на рёбрах раскладывается ортогонально (Jiang, Lim, Yao, Ye 2011): градиент `s_j - s_i`
(иерархия: у каждой страны «высота», поток течёт вниз) плюс остаток — ротор и гармоническая часть
(циркуляция, которую никакая иерархия не объясняет). Высоты — наименьшие квадраты `B s ≈ f`, B — матрица
инцидентности рёбер.

**Мера** — доля энергии остатка `‖f − B s‖² / ‖f‖²`. **Нулевая модель** — потоки без структуры
(независимый шум на рёбрах): ожидаемая доля равна доле размерности циклов в пространстве рёбер,
`1 − (n_узлов − 1) / n_рёбер` для связного графа. Поэтому циркуляцию сравнивают с этим числом, а не с
нулём: даже шум «циркулирует». Интервал — бутстреп по периодам.

Применение к данным — после ворот К13 (ADR-0007 П1): до этого число описательное.

@invariant: на чисто градиентных потоках доля равна нулю с точностью счёта
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from measure.harness import Estimate, register

#: Число повторов бутстрепа: при 2000 граница 95 % интервала устойчива до сотых (стандарт процентильного
#: бутстрепа, Efron, Tibshirani 1993, гл. 13).
N_BOOT = 2000
#: Зерно фиксирует только повторяемость перевыборки, а не параметр модели (TM-2).
SEED = 0


def edges(net: np.ndarray) -> list[tuple[int, int]]:
    """Рёбра i < j, по которым был поток в любую сторону."""
    n = net.shape[0]
    return [(i, j) for i in range(n) for j in range(i + 1, n) if net[i, j] != 0 or net[j, i] != 0]


def cyclic_share(flows: np.ndarray, support: list[tuple[int, int]] | None = None) -> float:
    """Доля энергии чистого потока, которую не объясняет никакая иерархия высот."""
    net = flows - flows.T
    pairs = support if support is not None else edges(np.abs(flows) + np.abs(flows.T))
    if not pairs:
        return float("nan")
    f = np.array([net[i, j] for i, j in pairs], dtype=float)
    total = float(f @ f)
    if total == 0:
        return float("nan")
    incidence = np.zeros((len(pairs), flows.shape[0]))
    for k, (i, j) in enumerate(pairs):
        incidence[k, i], incidence[k, j] = -1.0, 1.0
    heights, *_ = np.linalg.lstsq(incidence, f, rcond=None)
    rest = f - incidence @ heights
    return float(rest @ rest) / total


def null_share(n_nodes: int, n_edges: int) -> float:
    """Ожидаемая доля циркуляции у потоков без структуры на связном графе."""
    return 1.0 - (n_nodes - 1) / n_edges


@register
class Hodge:
    name: ClassVar[str] = "hodge"
    question: ClassVar[str] = "Есть ли в потоках переходов циркуляция сверх иерархии стран?"
    null_model: ClassVar[str] = (
        "независимый шум на рёбрах: доля 1 − (узлы − 1)/рёбра; сравнение с гравитационными потоками — "
        "в протоколе К9"
    )

    def measure(self, data: np.ndarray) -> Estimate:
        periods = np.asarray(data, dtype=float)
        total = periods.sum(axis=0)
        support = edges(np.abs(total) + np.abs(total.T))
        value = cyclic_share(total, support)
        rng = np.random.default_rng(SEED)
        boot = [
            cyclic_share(periods[rng.integers(0, len(periods), len(periods))].sum(axis=0), support)
            for _ in range(N_BOOT)
        ]
        low, high = np.nanpercentile(boot, [2.5, 97.5])
        return Estimate(
            value, float(low), float(high), null=null_share(total.shape[0], len(support))
        )
