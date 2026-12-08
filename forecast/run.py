"""Бэктест протокола 0001 (редакция 3): обучение на обучении, прогноз проверки, запись прогона (PIPELINE, шаг 6).

    python -m forecast.run --theta 90 --dev        # отладка: обучение → скользящая проверка ВНУТРИ обучения
    python -m forecast.run --theta 90 --official   # прогнозы на отложенный период; метрики не считаются

Два режима, и граница между ними — суть протокола (§7: отложенный период открывается один раз):

- **`--dev`** делит *обучающие* строки: подгонка по t0 ≤ 16.04.2024, проверка — 01.05–17.12.2024 (исходы
  подгонки закрыты к 30.04). Печатает меры. Отложенный период не читается. Для отладки кода; тут нельзя
  подбирать параметры и признаки (TM-8) — результат ни на что не влияет.
- **`--official`** обучает на `split = train`, предсказывает `split = test` и пишет
  `runs/<run_id>/predictions.parquet` (`qid, b, t0, a, y, tau, p_model, p_base1, p_base2, p_base3`),
  `run.json` (хэши входов, версия протокола, git-хэш, параметры, базовые уровни) и `model.json`
  (коэффициенты). **Меры на проверке здесь не считаются** — это отдельное действие по слову владельца.
  Нужно чистое git-дерево: прогон привязан к коммиту. Прогон с тем же `run_id` не перезаписывается:
  новый код — новый хэш — новый прогон.

`run_id` = `p0001r<редакция>-<git sha 7>-theta<θ>`.

@invariant: цель строк проверки не участвует ни в обучении, ни в базовых уровнях, ни в признаках
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from collect.config import ROOT, Settings
from explain import features as ft
from forecast import baselines as bl
from forecast import logit
from ledger import score as sc

PROTOCOL_REVISION = 3
PROTOCOL_FILE = ROOT / "experiments" / "0001-protokol-bektesta.md"
INNER_END = date(2024, 4, 30)
KEYS = ("90", "200", "500", "rel90")


def git_state() -> tuple[str, bool]:
    """(короткий хэш HEAD, есть ли незакоммиченные изменения отслеживаемых файлов)."""
    sha = subprocess.run(
        ["git", "rev-parse", "--short=7", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    return sha, bool(dirty)


def run_id(key: str, sha: str) -> str:
    return f"p0001r{PROTOCOL_REVISION}-{sha}-theta{key}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_and_predict(
    sample: pd.DataFrame, fit_mask: pd.Series, predict_mask: pd.Series, train_end: date
) -> tuple[pd.DataFrame, dict]:
    """Обучить модель и базовые уровни на `fit_mask`, предсказать `predict_mask`.

    Цель строк `predict_mask` (`y`, `tau`) в обучение не попадает: функция берёт `y` только из `fit`.
    """
    fit_rows = sample[fit_mask]
    rows = sample[predict_mask]
    model = logit.fit(fit_rows)
    preds = bl.predict_all(rows, fit_rows, train_end)
    out = rows[["qid", "b", "t0", "a", "y", "tau"]].copy()
    out["p_model"] = model.predict(rows)
    for name, p in preds.items():
        out[name] = p
    info = {
        "fit_rows": len(fit_rows),
        "fit_t0": [str(fit_rows["t0"].min().date()), str(fit_rows["t0"].max().date())],
        "fit_positive_rate": float(fit_rows["y"].mean()),
        "baseline1_constant": bl.constant_rate(fit_rows, train_end),
        "baseline2_by_n_origin": bl.rate_by_origin(fit_rows, train_end),
        "coefficients": model.coefficients(),
    }
    return out.reset_index(drop=True), info


def load_sample(data_dir: Path, key: str) -> pd.DataFrame:
    return pd.read_parquet(ft.samples_dir(data_dir) / f"theta={key}.parquet")


def official_run(data_dir: Path, key: str) -> Path:
    """Официальный прогон: прогнозы на проверку, без метрик. Требует чистое дерево, не перезаписывает."""
    sha, dirty = git_state()
    if dirty:
        raise RuntimeError(
            "дерево git не чистое: официальный прогон привязан к коммиту (используйте --dev)"
        )
    rid = run_id(key, sha)
    out_dir = data_dir / "runs" / rid
    if out_dir.exists():
        raise FileExistsError(f"прогон {rid} уже есть и не перезаписывается: новый код — новый хэш")
    sample_path = ft.samples_dir(data_dir) / f"theta={key}.parquet"
    sample = pd.read_parquet(sample_path)
    train_end = ft.TRAIN_END
    preds, info = fit_and_predict(
        sample, sample["split"] == "train", sample["split"] == "test", train_end
    )

    out_dir.mkdir(parents=True)
    preds.to_parquet(out_dir / "predictions.parquet", compression="zstd", index=False)
    run = {
        "run_id": rid,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": {
            "file": str(PROTOCOL_FILE.relative_to(ROOT).as_posix()),
            "revision": PROTOCOL_REVISION,
            "sha256": sha256_file(PROTOCOL_FILE),
        },
        "git_sha": sha,
        "theta": key,
        "input": {"file": sample_path.name, "sha256": sha256_file(sample_path), "rows": len(sample)},
        "train_end": str(train_end),
        "model": {"class": "LogisticRegression", "params": logit.PARAMS, "features": logit.NAMES},
        "baselines": {
            "1": "средняя частота цели за последние 180 дней обучения",
            "2": "частота цели по классам числа стран-источников (1, 2, 3+) за те же 180 дней",
            "3": "прошлый коридор: corr_p как вероятность",
        },
        "fit": {k: v for k, v in info.items() if k != "coefficients"},
        "predicted_rows": len(preds),
        "scored": False,
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
    }  # fmt: skip
    (out_dir / "run.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "model.json").write_text(
        json.dumps(info["coefficients"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir


def inner_masks(sample: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Маски отладочного разбиения ВНУТРИ обучения: подгонка (исходы закрыты к 30.04.2024) и проверка."""
    train = sample["split"] == "train"
    fit_mask = train & (sample["t0"] <= pd.Timestamp(INNER_END - timedelta(days=ft.HORIZON)))
    valid_mask = train & (sample["t0"] > pd.Timestamp(INNER_END))
    return fit_mask, valid_mask


def dev_validate(data_dir: Path, key: str) -> dict[str, float]:
    """Отладочная проверка ВНУТРИ обучения: подгонка до 16.04.2024, проверка 01.05–17.12.2024."""
    sample = load_sample(data_dir, key)
    fit_mask, valid_mask = inner_masks(sample)
    preds, _ = fit_and_predict(sample, fit_mask, valid_mask, INNER_END)
    y = preds["y"].to_numpy()
    scores = {
        name: sc.brier(preds[name].to_numpy(), y)
        for name in ("p_model", "p_base1", "p_base2", "p_base3")
    }
    scores["skill_vs_1"] = sc.skill(scores["p_model"], scores["p_base1"])
    scores["skill_vs_2"] = sc.skill(scores["p_model"], scores["p_base2"])
    scores["skill_vs_3"] = sc.skill(scores["p_model"], scores["p_base3"])
    scores["auc_model"] = sc.auc(preds["p_model"].to_numpy(), y)
    days = preds["t0"].to_numpy()
    for i in (1, 2, 3):  # блочный бутстреп по дням: строки дня зависимы (волны событий)
        boot = sc.bootstrap_brier_skill(
            days, preds["p_model"].to_numpy(), preds[f"p_base{i}"].to_numpy(), y
        )
        scores[f"ci_vs_{i}"] = (boot["lo"], boot["hi"])
    scores["rows"] = len(preds)
    scores["rate"] = float(y.mean())
    return scores


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Бэктест протокола 0001 (ред. 3)")
    ap.add_argument("--theta", choices=KEYS, default="90")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true", help="проверка внутри обучения (отладка)")
    mode.add_argument(
        "--official", action="store_true", help="прогнозы на отложенный период, без метрик"
    )
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    if args.dev:
        s = dev_validate(data_dir, args.theta)
        head = f"[dev, внутри обучения] θ={args.theta}: строк {s['rows']:,}, частота цели {s['rate']:.2%}"
        intervals = ", ".join(
            f"б{i} [{s[f'ci_vs_{i}'][0]:+.3f}; {s[f'ci_vs_{i}'][1]:+.3f}]" for i in (1, 2, 3)
        )
        sys.stdout.write(
            head.replace(",", " ", 1) + "\n"
            f"Брайер: модель {s['p_model']:.6f} | б1 {s['p_base1']:.6f} | б2 {s['p_base2']:.6f} | б3 {s['p_base3']:.6f}\n"
            f"скилл модели против б1 {s['skill_vs_1']:+.3f}, б2 {s['skill_vs_2']:+.3f}, б3 {s['skill_vs_3']:+.3f}; "
            f"AUC {s['auc_model']:.3f}\n"
            f"95 % интервал скилла (блоки по дням): {intervals}\n"
        )
        return 0
    out = official_run(data_dir, args.theta)
    sys.stdout.write(f"прогон записан: {out} (меры на проверке не считались)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
