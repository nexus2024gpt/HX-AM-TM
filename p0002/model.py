"""Модель и базовые уровни протокола 0002: логистика 0001 + размеры стран, б1–б6, перекалибровка (§6, §7).

Модель — та же логистическая регрессия, что в 0001 (`forecast.logit.PARAMS`, стандартизация, без подбора), на
признаках 0001 плюс `log_size_a`, `log_size_b`. Группы признаков: страны (`from_*`, `to_*` — постоянные эффекты,
статическая гравитация), сила явления (`log_n_origin`, `log_views_d`, `log_views_T`, `log_growth`,
`log_n_projects`), **пара** — только `corr_p`, `log_corr_n`, `corr_tau_mean`, размеры.

Базовые уровни (строятся только по обучающим строкам, «последние 180 дней» — t0 из [end − 179, end]):

| № | что |
|---|---|
| б1 | частота цели за последние 180 дней |
| б2 | частота по классам числа стран-источников (1, 2, 3+) за те же 180 дней |
| б3 | `corr_p` как вероятность |
| б4 | частота цели по стране B за те же 180 дней (страны нет — общая частота) |
| б5 | логистика только на `log_size_a`, `log_size_b` (гравитационная) |
| б6 | модель без признаков пары `corr_*` |

**Перекалибровка (§6):** у логистических (модель, б5, б6) после подгонки на всех строках обучения подбирается
один сдвиг свободного члена δ: средний прогноз на строках последних 180 дней обучения равен их фактической
частоте. Наклон не меняется. Прогнозы пишутся с δ (основные) и без него (для сравнения).

@invariant: обучение и δ — только по переданным обучающим строкам; цель других строк не читается
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from forecast import baselines as bl
from forecast import logit

SIZES = ["log_size_a", "log_size_b"]
NAMES = [*logit.NAMES, *SIZES]
PAIR = ["corr_p", "log_corr_n", "corr_tau_mean"]
VARIANTS = {
    "model": NAMES,
    "base5": SIZES,
    "base6": [n for n in NAMES if n not in PAIR],
}
DELTA_BOUND = 20.0


def design(df: pd.DataFrame) -> np.ndarray:
    """Матрица признаков в порядке `NAMES`."""
    return np.hstack([logit.design(df), df[SIZES].to_numpy(dtype=float)])


@dataclass
class Fitted:
    """Подогнанная логистика на подмножестве признаков и сдвиг δ."""

    columns: list[str]
    pipeline: Pipeline
    delta: float

    def _idx(self) -> list[int]:
        return [NAMES.index(c) for c in self.columns]

    def logit_raw(self, rows: pd.DataFrame) -> np.ndarray:
        return self.pipeline.decision_function(design(rows)[:, self._idx()])

    def predict(self, rows: pd.DataFrame, recalibrated: bool = True) -> np.ndarray:
        z = self.logit_raw(rows) + (self.delta if recalibrated else 0.0)
        return np.clip(expit(z), bl.EPS, 1 - bl.EPS)

    def coefficients(self) -> dict[str, float]:
        coef = self.pipeline.named_steps["logit"].coef_[0]
        out = {n: float(c) for n, c in zip(self.columns, coef, strict=True)}
        out["intercept"] = float(self.pipeline.named_steps["logit"].intercept_[0])
        out["delta"] = self.delta
        return out


def solve_delta(z: np.ndarray, rate: float) -> float:
    """δ: среднее expit(z + δ) = rate (монотонно по δ, корень единственный)."""
    if not 0.0 < rate < 1.0:
        raise ValueError("частота последних 180 дней должна быть строго между 0 и 1")
    return float(
        brentq(lambda d: expit(z + d).mean() - rate, -DELTA_BOUND, DELTA_BOUND, xtol=1e-10)
    )


def fit_variant(train: pd.DataFrame, columns: list[str], end: date) -> Fitted:
    """Подогнать логистику на `columns` и δ по последним 180 дням обучения (t0 ≤ `end`)."""
    if train["y"].nunique() < 2:
        raise ValueError("в обучении нет обоих классов цели")
    idx = [NAMES.index(c) for c in columns]
    pipe = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(**logit.PARAMS))])
    pipe.fit(design(train)[:, idx], train["y"].to_numpy())
    recent = bl.window(train, end)
    z = pipe.decision_function(design(recent)[:, idx])
    return Fitted(columns, pipe, solve_delta(z, float(recent["y"].mean())))


def rate_by_target(train: pd.DataFrame, end: date) -> dict[str, float]:
    """Базовый уровень 4: частота цели по стране B за последние 180 дней обучения."""
    recent = bl.window(train, end)
    return {str(b): float(g["y"].mean()) for b, g in recent.groupby("b")}


def predict_all(rows: pd.DataFrame, train: pd.DataFrame, end: date) -> tuple[pd.DataFrame, dict]:
    """Прогнозы модели и б1–б6 для `rows` (обучение — только `train`) и сведения для аудита."""
    out = rows[["qid", "b", "t0", "d", "a", "y", "tau"]].copy()
    fitted = {name: fit_variant(train, cols, end) for name, cols in VARIANTS.items()}
    out["p_model"] = fitted["model"].predict(rows)
    out["p_model_raw"] = fitted["model"].predict(rows, recalibrated=False)
    old = bl.predict_all(rows, train, end)
    out["p_base1"], out["p_base2"], out["p_base3"] = old["p_base1"], old["p_base2"], old["p_base3"]
    by_b = rate_by_target(train, end)
    overall = bl.constant_rate(train, end)
    out["p_base4"] = np.clip(
        rows["b"].map(by_b).fillna(overall).to_numpy(dtype=float), bl.EPS, 1 - bl.EPS
    )
    for name in ("base5", "base6"):
        out[f"p_{name}"] = fitted[name].predict(rows)
        out[f"p_{name}_raw"] = fitted[name].predict(rows, recalibrated=False)
    info = {
        "fit_rows": len(train),
        "fit_t0": [str(train["t0"].min().date()), str(train["t0"].max().date())],
        "fit_positive_rate": float(train["y"].mean()),
        "recent_rate": overall,
        "baseline2_by_n_origin": bl.rate_by_origin(train, end),
        "baseline4_by_target": by_b,
        "coefficients": {name: f.coefficients() for name, f in fitted.items()},
    }
    return out.reset_index(drop=True), info
