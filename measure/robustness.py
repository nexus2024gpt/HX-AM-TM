"""Запас по шуму η_c: сколько порчи данных выдерживает вывод (К7 — условие засчёта утверждений уровней 1–2).

ADR-0002 §4.4 п. 6, ADR-0007: каждое утверждение уровней 1–2 засчитывается только с η_c. Порча — данных и
определений, а не параметров модели. Виды порчи — те же, что в протоколе 0004 (управляемая порча):

- `noise` — к просмотрам добавлен гауссов шум σ = η, строки ниже порога отброшены (шум у порога);
- `depth` — в каждой стране и дне остаются N = η строк с наибольшими просмотрами (глубина топ-N);
- `ceil` — просмотры округлены вверх до шага η (точность значения).

Вывод — функция `claim(panel) -> bool`: тот же расчёт, что дал утверждение, с тем же правилом решения
(например, «нижняя граница интервала выше нуля»). Для каждого η сетки — `N_REP` повторов порчи с разными
зёрнами; доля повторов, где вывод держится, — кривая. **η_c — последнее η сетки (по нарастанию порчи), до
которого включительно вывод держится не реже `HOLD` во всех точках.** Правило записано до любого расчёта
(TM-9); η_c = None — вывод не держится уже при самой слабой порче.

Это не измеритель стенда (вход — вывод, а не таблица), поэтому без `@register`; проверка — `tests/test_robustness.py`.

@invariant: порча не меняет исходную панель; кривая монотонна по построению η_c, а не по подгонке
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Доля повторов, при которой вывод считается выдержавшим порчу: 0,9 — вывод может сорваться в одном повторе
#: из десяти по случайности порчи, но не чаще; та же планка, что у 90 % интервалов отчётов 0001–0002.
HOLD = 0.9
#: Повторов на точку сетки: при истинной доле 0,9 стандартная ошибка доли из 20 — 0,07; порча `depth` и
#: `ceil` детерминирована, для них хватает одного (повторы не нужны, но и не вредят).
N_REP = 20
#: Порог события источника A (протокол 0001): шумные строки ниже него отбрасываются, как у источника.
THRESHOLD = 90


def noise(panel: pd.DataFrame, eta: float, rng: np.random.Generator) -> pd.DataFrame:
    """Гауссов шум σ = η к просмотрам, строки ниже порога отброшены."""
    out = panel.copy()
    out["views"] = out["views"] + rng.normal(0.0, eta, len(out))
    return out[out["views"] >= THRESHOLD].reset_index(drop=True)


def depth(panel: pd.DataFrame, eta: float, rng: np.random.Generator) -> pd.DataFrame:
    """В каждой стране и дне — `int(η)` строк с наибольшими просмотрами."""
    del rng  # детерминированная порча
    ranked = panel.sort_values("views", ascending=False, kind="stable")
    return ranked.groupby(["country", "day"], sort=False).head(int(eta)).reset_index(drop=True)


def ceil(panel: pd.DataFrame, eta: float, rng: np.random.Generator) -> pd.DataFrame:
    """Просмотры округлены вверх до шага η."""
    del rng
    out = panel.copy()
    out["views"] = np.ceil(out["views"] / eta) * eta
    return out


CORRUPTIONS: dict[str, Callable[[pd.DataFrame, float, np.random.Generator], pd.DataFrame]] = {
    "noise": noise,
    "depth": depth,
    "ceil": ceil,
}


@dataclass(frozen=True)
class Curve:
    """Кривая выживания вывода: η по нарастанию порчи, доля повторов, где вывод держится, и η_c."""

    kind: str
    etas: tuple[float, ...]
    hold: tuple[float, ...]
    eta_c: float | None


def eta_c(
    claim: Callable[[pd.DataFrame], bool],
    panel: pd.DataFrame,
    kind: str,
    etas: Sequence[float],
    n_rep: int = N_REP,
    seed: int = 0,
) -> Curve:
    """η_c вывода `claim` для порчи `kind`; `etas` — по нарастанию порчи (для `depth` — по убыванию N)."""
    corrupt = CORRUPTIONS[kind]
    rng = np.random.default_rng(seed)
    shares = []
    for eta in etas:
        held = [bool(claim(corrupt(panel, eta, rng))) for _ in range(n_rep)]
        shares.append(float(np.mean(held)))
    last = None
    for eta, share in zip(etas, shares, strict=True):
        if share < HOLD:
            break
        last = float(eta)
    return Curve(kind, tuple(float(e) for e in etas), tuple(shares), last)
