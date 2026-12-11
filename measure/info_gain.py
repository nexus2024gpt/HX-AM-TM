"""Прирост информации вне выборки — «смысл» закономерности (концепция §8.1; К13, К6, К17; ADR-0007 П1).

Вопрос один: сколько информации об исходе (переход случился или нет) дают добавочные признаки **сверх базовой
модели** на данных, которых модель не видела. Мера — средняя разность логарифмических потерь на проверочной
части, в битах на наблюдение:

    gain = mean( log2 p_full(y) − log2 p_base(y) )

Обе модели — логистические, обучаются только на обучающей части (без штрафа: штраф — решение протокола, а не
измерителя). Прирост больше нуля значит, что признаки несут информацию вне выборки; при отсутствии связи он
около нуля и чуть ниже (переобучение лишних параметров). Это направленная форма переноса энтропии для
бинарного исхода (Schreiber 2000; Barnett, Barrett, Seth 2009): та же величина, посчитанная по вложенным
моделям.

Интервал — бутстреп по блокам проверочной части (например, неделям): наблюдения внутри блока зависимы, и
перевыборка по одному наблюдению сузила бы интервал ложно. Нулевая модель — 0.

@invariant: проверочная часть не участвует в подгонке; зерно фиксирует только перевыборку
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from sklearn.linear_model import LogisticRegression

from measure.harness import Estimate, register

#: Повторов бутстрепа: стандарт процентильного интервала (Efron, Tibshirani 1993, гл. 13).
N_BOOT = 2000
#: Зерно — повторяемость перевыборки, не параметр модели (TM-2).
SEED = 0
#: Нижняя граница вероятности в логарифме: защищает от log(0) у уверенной модели.
EPS = 1e-12


@dataclass(frozen=True)
class GainData:
    """Входы измерителя: признаки базы и добавки, исход, разметка обучения и проверки, блоки проверки."""

    x_base: np.ndarray
    x_add: np.ndarray
    y: np.ndarray
    train: np.ndarray
    block: np.ndarray


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    if x_train.shape[1] == 0:
        return np.full(len(x_test), y_train.mean())
    model = LogisticRegression(C=np.inf, max_iter=2000)  # без штрафа
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def pointwise_gain(data: GainData) -> np.ndarray:
    """Прирост по каждому проверочному наблюдению, в битах."""
    tr, te = data.train, ~data.train
    full = np.hstack([data.x_base, data.x_add])
    p_base = _fit_predict(data.x_base[tr], data.y[tr], data.x_base[te])
    p_full = _fit_predict(full[tr], data.y[tr], full[te])
    y = data.y[te]

    def loglik(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, EPS, 1 - EPS)
        return np.where(y == 1, np.log2(p), np.log2(1 - p))

    return loglik(p_full) - loglik(p_base)


def block_bootstrap(
    values: np.ndarray, blocks: np.ndarray, n_boot: int = N_BOOT
) -> tuple[float, float]:
    """95 % интервал среднего при перевыборке целых блоков."""
    ids, inverse = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(ids))
    counts = np.bincount(inverse, minlength=len(ids))
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


@register
class InfoGain:
    name: ClassVar[str] = "info_gain"
    question: ClassVar[str] = (
        "Сколько информации об исходе дают добавочные признаки сверх базовой модели — вне выборки?"
    )
    null_model: ClassVar[str] = (
        "признаки без связи с исходом: прирост около нуля, интервал накрывает 0"
    )

    def measure(self, data: GainData) -> Estimate:
        gains = pointwise_gain(data)
        low, high = block_bootstrap(gains, data.block[~data.train])
        return Estimate(float(gains.mean()), low, high, null=0.0)
