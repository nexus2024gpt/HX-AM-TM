"""Логистическая модель прогноза «явление появится в B за 14 дней» (протокол 0001, §6; PIPELINE, шаг 6).

Первый бэктест намеренно простой (PIPELINE §2): одна логистическая регрессия на явных признаках,
**без подбора гиперпараметров** — параметры sklearn по умолчанию (L2, C = 1), стандартизация признаков,
без весов классов (меры протокола — Брайер и калибровка, им нужны честные вероятности, а не
сбалансированная классификация). Любое «улучшение» после взгляда на проверку — запрещённый перебор (TM-8,
протокол §12): новые признаки и модели входят только новым протоколом (0002).

Признаки (`design`): страны-источники и страна цели (14 бинарных), `log(n_origin)`, `log(1 + просмотры)`
в день события и в t0, `log(рост)`, `log(1 + число разделов)`, частота коридора `corr_p`,
`log(1 + число испытаний)`, средний лаг коридора. Страны-источники и страна цели несут размер аудитории —
главный сигнал в данных (шаги 4–5); сложной модели его мало, поэтому обыгрывать «прошлый коридор» надо за
счёт остального.

@invariant: обучается только на переданных строках; не читает цель других строк
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from forecast.baselines import EPS
from measure import events as ev

FROM = [f"from_{c}" for c in ev.PROTOCOL_COUNTRIES]
TO = [f"to_{c}" for c in ev.PROTOCOL_COUNTRIES]
NAMES = [
    *FROM,
    *TO,
    "log_n_origin",
    "log_views_d",
    "log_views_T",
    "log_growth",
    "log_n_projects",
    "corr_p",
    "log_corr_n",
    "corr_tau_mean",
]
#: Параметры зафиксированы здесь и в `run.json` прогона; подбора нет.
# L2-штраф — значение sklearn по умолчанию (явный `penalty` в версии 1.8 объявлен устаревшим).
PARAMS = {"C": 1.0, "solver": "lbfgs", "max_iter": 500, "class_weight": None}


def design(df: pd.DataFrame) -> np.ndarray:
    """Матрица признаков в порядке `NAMES`."""
    base = df[[*FROM, *TO]].to_numpy(dtype=float)
    extra = np.column_stack(
        [
            np.log(df["n_origin"].to_numpy(dtype=float)),
            df["log_views_d"].to_numpy(dtype=float),
            df["log_views_T"].to_numpy(dtype=float),
            np.log(np.clip(df["growth"].to_numpy(dtype=float), 1e-3, 1e3)),
            np.log1p(df["n_projects_d"].to_numpy(dtype=float)),
            df["corr_p"].to_numpy(dtype=float),
            np.log1p(df["corr_n"].to_numpy(dtype=float)),
            df["corr_tau_mean"].to_numpy(dtype=float),
        ]
    )
    return np.hstack([base, extra])


@dataclass
class LogitModel:
    pipeline: Pipeline

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.pipeline.predict_proba(design(rows))[:, 1]
        return np.clip(p, EPS, 1 - EPS)

    def coefficients(self) -> dict[str, float]:
        """Коэффициенты в стандартизованных признаках (для аудита прогона)."""
        coef = self.pipeline.named_steps["logit"].coef_[0]
        out = {name: float(c) for name, c in zip(NAMES, coef, strict=True)}
        out["intercept"] = float(self.pipeline.named_steps["logit"].intercept_[0])
        return out


def fit(train: pd.DataFrame) -> LogitModel:
    """Обучить на обучающих строках (`train` обязан содержать только `split = train`)."""
    if train["y"].nunique() < 2:
        raise ValueError("в обучении нет обоих классов цели")
    pipe = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(**PARAMS))])
    pipe.fit(design(train), train["y"].to_numpy())
    return LogitModel(pipe)
