"""Синхронность внимания пары стран: ходят ли общие ряды внимания A и B вместе вне календаря (R1; К11).

ADR-0002 §5, R1: взаимная корреляция рядов после вычитания недельного и сезонного цикла, нулевая модель —
суррогаты со случайными фазами (Theiler et al. 1992): спектр ряда сохранён, связь с другим рядом разрушена.

Ряд страны — суммарное внимание за день (например, просмотры всех явлений панели). Очистка — в логарифме:
  1. вычитается среднее по дню недели (недельный цикл);
  2. вычитаются линейный тренд и две годовые гармоники (МНК): одно скользящее среднее оставляет от годовой
     синусоиды около 10 % амплитуды (усиление окна 91 день на периоде 365 — 0,90), а этот остаток общий у
     стран одного полушария и фазовыми суррогатами не ловится — R1 была бы завышена;
  3. вычитается центрированное скользящее среднее за `SEASON_DAYS` (медленные волны, не годовые).
Мера — корреляция Пирсона остатков в один и тот же день. `Estimate.null` — средняя корреляция с
фазовыми суррогатами остатка B; интервал — бутстреп подвижными блоками по `BLOCK_DAYS` (пары дней берутся
вместе, автокорреляция внутри блока сохранена).

Общий календарь (праздники, мировые события в один день) остаётся в остатках: R1 меряет синхронность, а не
её причину — вывод о канале между странами по R1 не делается.

@invariant: ряды одной длины и без пропусков; пропущенный день сбора не заменяется нулём (TM-5) — вызывающий
режет ряд до общего непрерывного отрезка
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from measure.harness import Estimate, register

#: Окно сезона и тренда — 91 день (квартал): короче — съест многонедельные волны, которые и есть сигнал R1
#: («в полосах дольше недели»); длиннее — оставит смену сезона общей для всех стран северного полушария.
SEASON_DAYS = 91
#: Блок бутстрепа — 28 дней: четыре недельных цикла, автокорреляция остатков внутри блока сохраняется.
BLOCK_DAYS = 28
YEAR_DAYS = 365.25
N_SURR = 500
N_BOOT = 1000
SEED = 0


@dataclass(frozen=True)
class SeriesPair:
    """Суммарное внимание A и B по дням (> 0), общий непрерывный отрезок; `weekday` — день недели 0–6."""

    att_a: np.ndarray
    att_b: np.ndarray
    weekday: np.ndarray


def residual(att: np.ndarray, weekday: np.ndarray) -> np.ndarray:
    """log-ряд без недельного цикла и без сезона-тренда; края, где окно сезона неполное, отрезаются."""
    x = np.log(np.asarray(att, float))
    means = np.array([x[weekday == d].mean() for d in range(7)])
    x = x - means[weekday]
    t = np.arange(len(x))
    w = 2 * np.pi * t / YEAR_DAYS
    design = np.column_stack(
        [np.ones_like(w), t, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]
    )
    x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    kernel = np.ones(SEASON_DAYS) / SEASON_DAYS
    smooth = np.convolve(x, kernel, mode="valid")
    half = SEASON_DAYS // 2
    return x[half : half + len(smooth)] - smooth


def phase_surrogate(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ряд с тем же амплитудным спектром и случайными фазами."""
    spec = np.fft.rfft(x)
    phases = rng.uniform(0, 2 * np.pi, len(spec))
    phases[0] = 0.0
    if len(x) % 2 == 0:
        phases[-1] = 0.0
    return np.fft.irfft(np.abs(spec) * np.exp(1j * phases), n=len(x))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


@register
class AttentionSync:
    name: ClassVar[str] = "attention_sync"
    question: ClassVar[str] = "Ходят ли ряды внимания A и B вместе сверх недельного цикла и сезона?"
    null_model: ClassVar[str] = (
        "фазовые суррогаты остатка B: спектр сохранён, связь с A разрушена (Theiler 1992)"
    )

    def measure(self, data: SeriesPair) -> Estimate:
        wd = np.asarray(data.weekday, int)
        a, b = residual(data.att_a, wd), residual(data.att_b, wd)
        value = corr(a, b)
        rng = np.random.default_rng(SEED)
        null = float(np.mean([corr(a, phase_surrogate(b, rng)) for _ in range(N_SURR)]))
        n, n_blocks = len(a), int(np.ceil(len(a) / BLOCK_DAYS))
        boot = []
        for _ in range(N_BOOT):
            starts = rng.integers(0, n - BLOCK_DAYS + 1, size=n_blocks)
            idx = (starts[:, None] + np.arange(BLOCK_DAYS)).ravel()[:n]
            boot.append(corr(a[idx], b[idx]))
        low, high = np.percentile(boot, [2.5, 97.5])
        return Estimate(value, float(low), float(high), null=null)
