"""Меры оценки прогнозов протокола 0001 (§8, PIPELINE шаг 7): Брайер, разложение Мёрфи, скилл, лог-потеря, AUC, точность в топ-N, калибровка, бутстреп по дням.

Все числа отчёта пишет код (TM-2). Функции чистые: на входе вероятности и исходы (0/1), на выходе числа.

- **Брайер** — средний квадрат ошибки вероятности; **скилл** = 1 − Брайер_модели / Брайер_базового (> 0 —
  модель лучше базового уровня). Скилл относительно константы-средней — ноль по определению.
- **Разложение Мёрфи** на 10 корзин (**равной численности** по рангу прогноза: при редкой цели корзины
  равной ширины почти все пусты): `Брайер ≈ надёжность − разрешение + неопределённость`. Тождество точное
  для прогноза, заменённого средним по корзине (`brier_binned`); разница с настоящим Брайером
  (`remainder`) — разброс прогноза и его связь с исходом внутри корзины, при 10 корзинах мала.
- **Точность в топ-N** — доля исходов 1 среди N прогнозов с наибольшей вероятностью.
- **Блочный бутстреп по дням** (`bootstrap_brier_skill`): строки одного дня зависимы (волны событий,
  `experiments/0001-vyborka.md`), поэтому ресэмплируются **дни**, а не строки.

Здесь нет ни путей, ни чтения данных: что и на каком периоде считать, решает вызывающий; на периоде
проверки меры применяются один раз и по слову владельца (протокол §7).

- **CRPS для лага τ** (мера «когда», протокол §8): прогноз — дискретное распределение лага; CRPS строки =
  `Σ_k (F(k) − 1[τ ≤ k])²` по k = 1…`TAU_SUPPORT`. Прогноз модели — эмпирическое распределение лага среди
  **обучающих** положительных строк той же пары (A, B), если их не меньше `MIN_PAIR`, иначе общее; базовый
  уровень — общее распределение. Оценивается только на строках, где событие случилось (`y = 1`).

@invariant: чистые функции; случайность только в бутстрепе и только с заданным зерном
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss as _log_loss
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def skill(bs_model: float, bs_ref: float) -> float:
    """Скилл против базового уровня (Брайер, CRPS): > 0 — модель лучше.

    Если у базового уровня потеря ровно 0, делить не на что: скилл 0 при такой же безупречной модели
    и −∞ при худшей.
    """
    if bs_ref == 0.0:
        return 0.0 if bs_model == 0.0 else float("-inf")
    return 1.0 - bs_model / bs_ref


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    return float(_log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def precision_at_n(p: np.ndarray, y: np.ndarray, n: int) -> float:
    """Доля исходов 1 среди n прогнозов с наибольшей вероятностью (при равных — по порядку строк)."""
    order = np.argsort(-np.asarray(p, dtype=float), kind="stable")[:n]
    return float(np.mean(np.asarray(y)[order]))


def _bins(p: np.ndarray, bins: int) -> np.ndarray:
    """Номера корзин равной численности (по рангу прогноза; при равных — по порядку строк)."""
    ranks = pd.Series(np.asarray(p, dtype=float)).rank(method="first").to_numpy() - 1
    return np.minimum((ranks * bins / len(p)).astype(int), bins - 1)


def murphy(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict[str, float]:
    """Разложение Брайера: надёжность (reliability), разрешение (resolution), неопределённость."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    base = y.mean()
    idx = _bins(p, bins)
    rel = res = 0.0
    n = len(p)
    for k in range(bins):
        m = idx == k
        nk = int(m.sum())
        if nk == 0:
            continue
        pk, ok = p[m].mean(), y[m].mean()
        rel += nk * (pk - ok) ** 2 / n
        res += nk * (ok - base) ** 2 / n
    unc = base * (1 - base)
    return {
        "reliability": rel,
        "resolution": res,
        "uncertainty": unc,
        "brier_binned": rel - res + unc,
        "remainder": brier(p, y) - (rel - res + unc),
    }


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """По корзинам равной численности: число строк, средний прогноз, доля исходов."""
    idx = _bins(p, bins)
    df = pd.DataFrame(
        {"bin": idx, "p": np.asarray(p, dtype=float), "y": np.asarray(y, dtype=float)}
    )
    out = df.groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"), mean_y=("y", "mean"))
    return out.reset_index()


def bootstrap_brier_skill(
    days: np.ndarray,
    p_model: np.ndarray,
    p_ref: np.ndarray,
    y: np.ndarray,
    n_boot: int = 500,
    seed: int = 20261208,
    block_days: int = 1,
) -> dict[str, float]:
    """Скилл модели против базового уровня и 95 %-й интервал бутстрепа блоками дней.

    `block_days = 1` (по умолчанию) — ресэмплируются отдельные дни; `block_days = 7` — недели: блок —
    подряд идущие `block_days` календарных дней от первого дня выборки. Волны событий длятся дольше суток
    (24–29.07.2024 — шесть дней), поэтому блок в один день может занижать неопределённость.
    """
    y = np.asarray(y, dtype=float)
    se_m = (np.asarray(p_model, dtype=float) - y) ** 2
    se_r = (np.asarray(p_ref, dtype=float) - y) ** 2
    if block_days == 1:
        codes, uniq = pd.factorize(np.asarray(days))
    else:
        d = pd.to_datetime(np.asarray(days))
        codes, uniq = pd.factorize(((d - d.min()).days // block_days).to_numpy())
    sum_m = np.bincount(codes, weights=se_m, minlength=len(uniq))
    sum_r = np.bincount(codes, weights=se_r, minlength=len(uniq))
    point = 1.0 - sum_m.sum() / sum_r.sum()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boots = 1.0 - sum_m[picks].sum(axis=1) / sum_r[picks].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"skill": float(point), "lo": float(lo), "hi": float(hi), "days": len(uniq)}


def hindsight_constant_skill(p_model: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Скилл модели против константы «задним числом» — фактической частоты периода r с Брайером r(1 − r).

    Константа недостижима (она знает частоту проверки), поэтому это самая жёсткая простая база: если модель
    обыгрывает и её, выигрыш идёт от различения прогнозов, а не от удачной калибровки уровня.
    """
    y = np.asarray(y, dtype=float)
    r = float(y.mean())
    bs_ref = r * (1.0 - r)
    bs_model = brier(p_model, y)
    return {
        "rate": r,
        "brier_hindsight": bs_ref,
        "brier_model": bs_model,
        "skill": skill(bs_model, bs_ref),
    }


#: Лаг от дня первого события до события в B: в данных 2–16 дней; 20 — с запасом.
TAU_SUPPORT = 20
#: Меньше обучающих положительных строк у пары — берётся общее распределение лага.
MIN_PAIR = 30


def empirical_cdf(values: np.ndarray, support: int = TAU_SUPPORT) -> np.ndarray:
    """F(k) = доля значений ≤ k для k = 1…support; значения вне поддержки не допускаются."""
    values = np.asarray(values, dtype=int)
    if len(values) == 0:
        raise ValueError("пустая выборка лагов")
    if values.min() < 1 or values.max() > support:
        raise ValueError(f"лаг вне поддержки 1…{support}")
    counts = np.bincount(values, minlength=support + 1)[1:]
    return np.cumsum(counts) / len(values)


def crps_discrete(cdf: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """CRPS каждой строки: `cdf` — (строк × поддержка) или одномерный общий, `tau` — наблюдённые лаги."""
    tau = np.asarray(tau, dtype=int)
    k = np.arange(1, np.atleast_2d(cdf).shape[1] + 1)
    outcome = (tau[:, None] <= k[None, :]).astype(float)
    return ((np.atleast_2d(cdf) - outcome) ** 2).sum(axis=1)


def crps_tau(train_pos: pd.DataFrame, test_pos: pd.DataFrame) -> dict[str, float]:
    """CRPS лага: модель (по паре A → B) против общего распределения; строки — только с событием.

    `train_pos` / `test_pos`: колонки `a`, `b`, `tau` (положительные строки обучения и проверки).
    """
    pooled = empirical_cdf(train_pos["tau"].to_numpy())
    by_pair = {
        key: empirical_cdf(g["tau"].to_numpy())
        for key, g in train_pos.groupby(["a", "b"])
        if len(g) >= MIN_PAIR
    }
    pair_rows = [
        by_pair.get((a, b), pooled) for a, b in zip(test_pos["a"], test_pos["b"], strict=True)
    ]
    tau = test_pos["tau"].to_numpy()
    model = float(crps_discrete(np.vstack(pair_rows), tau).mean())
    base = float(crps_discrete(pooled, np.broadcast_to(tau, tau.shape)).mean())
    return {"model": model, "baseline": base, "skill": skill(model, base), "n": len(test_pos),
            "pairs_with_own_cdf": len(by_pair)}  # fmt: skip
