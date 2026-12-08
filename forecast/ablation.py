"""Абляция внутри обучения: откуда берётся скилл модели — из страны цели (размер аудитории) или из остального.

    python -m forecast.ablation --theta 90

Только отладочное разбиение **внутри обучения** (`forecast.run.inner_masks`): подгонка по t0 ≤ 16.04.2024,
проверка 01.05–17.12.2024. Отложенный период не читается — он оценён один раз (протокол §7), и повторять на
нём анализ нельзя. Результат ничего не меняет в вердикте; он помогает читать вердикт.

Сравниваются, по Брайер-скиллу против базового уровня 1 (константа за 180 дней) и AUC:
полная модель; только страны (источник, цель, число стран-источников); всё без стран; только коридор
(`corr_*`); и **частота цели по стране B за 180 дней** — один параметр на страну, которого нет среди
базовых уровней протокола (он вводит размер аудитории в базу сравнения).

@invariant: читает только обучающие строки; строки проверки (test) не участвуют
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from collect.config import Settings
from forecast import baselines as bl
from forecast import logit
from forecast import run as rn
from ledger import score as sc

COLUMN_GROUPS = {
    "полная модель": None,
    "только страны (источник, цель, n_origin)": "country",
    "без стран (всё остальное)": "rest",
    "только коридор (corr_*)": "corridor",
}


def _fit_predict(x_fit: np.ndarray, y_fit: np.ndarray, x_val: np.ndarray) -> np.ndarray:
    pipe = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(**logit.PARAMS))])
    pipe.fit(x_fit, y_fit)
    return np.clip(pipe.predict_proba(x_val)[:, 1], bl.EPS, 1 - bl.EPS)


def ablate(sample: pd.DataFrame) -> pd.DataFrame:
    """Таблица: вариант → скилл против константы и AUC на проверке внутри обучения."""
    fit_mask, valid_mask = rn.inner_masks(sample)
    fit, val = sample[fit_mask], sample[valid_mask]
    y = val["y"].to_numpy()
    idx = {n: i for i, n in enumerate(logit.NAMES)}
    country = [i for n, i in idx.items() if n.startswith(("from_", "to_"))] + [idx["log_n_origin"]]
    groups = {
        None: list(range(len(logit.NAMES))),
        "country": country,
        "rest": [i for i in range(len(logit.NAMES)) if i not in country],
        "corridor": [idx["corr_p"], idx["log_corr_n"], idx["corr_tau_mean"]],
    }
    x_fit, x_val = logit.design(fit), logit.design(val)
    preds = {
        name: _fit_predict(x_fit[:, cols], fit["y"].to_numpy(), x_val[:, cols])
        for name, key in COLUMN_GROUPS.items()
        for cols in [groups[key]]
    }
    recent = bl.window(fit, rn.INNER_END)
    by_country = recent.groupby("b")["y"].mean()
    p_country = val["b"].map(by_country).fillna(recent["y"].mean()).to_numpy()
    preds["частота по стране цели за 180 дней"] = np.clip(p_country, bl.EPS, 1 - bl.EPS)
    ref = sc.brier(np.full(len(val), bl.constant_rate(fit, rn.INNER_END)), y)
    rows = [
        {"вариант": name, "скилл против б1": sc.skill(sc.brier(p, y), ref), "AUC": sc.auc(p, y)}
        for name, p in preds.items()
    ]
    return pd.DataFrame(rows)


def share_of_full(table: pd.DataFrame, name: str) -> float:
    """Какую долю скилла полной модели даёт вариант `name`."""
    s = table.set_index("вариант")["скилл против б1"]
    return float(s[name] / s["полная модель"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Абляция внутри обучения")
    ap.add_argument("--theta", choices=rn.KEYS, default="90")
    args = ap.parse_args(argv)
    table = ablate(rn.load_sample(Settings.load().data_dir, args.theta))
    sys.stdout.write(
        f"θ={args.theta} (внутри обучения, скилл против б1)\n{table.round(4).to_string(index=False)}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
