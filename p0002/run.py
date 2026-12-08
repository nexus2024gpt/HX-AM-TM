"""Прогон протокола 0002: отладка внутри обучения и **одно** открытие отложенного периода (§11, §15).

    python -m p0002.run --dev --theta 90     # отладка: подгонка t0 ≤ 14.12.2024, проверка 01.01–14.06.2025
    python -m p0002.run --official           # ОТКРЫТИЕ 07–12.2025: только по слову владельца

`--official` — одна команда на все четыре порога, по порядку §11:

1. дерево git чистое; выборки обучения всех порогов есть, их хэши записываются;
2. **замок** `runs/HOLDOUT_OPENED_0002` создаётся атомарно (run_id всех порогов, git sha, хэши протокола и
   выборок обучения); если он уже есть — отказ. Всё дальнейшее идёт после замка: сбой тоже считается открытием;
3. панель 07–12.2025 строится из снимков в `derived/p0002/panel`; события пересчитываются с 06.2025 по данным до
   31.12.2025 (подтверждения 01–02.07 становятся видны);
4. строится выборка отложенного периода (t0 01.07–15.12.2025) и пишутся четыре прогона:
   `runs/<run_id>/predictions.parquet`, `run.json`, `model.json`. **Меры не считаются** — это `p0002.report`.

`run_id` = `p0002r<редакция>-<git sha 7>-theta<θ>`.

@invariant: до создания замка строки отложенного периода не строятся и не читаются; второе открытие отклоняется
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from collect.config import ROOT, Settings
from forecast import logit
from forecast import run as rn
from identity import qid as qid_mod
from p0002 import bounds as bd
from p0002 import events as pe
from p0002 import lock
from p0002 import model as md
from p0002 import sample as sp

PROTOCOL_REVISION = 2
PROTOCOL_FILE = ROOT / "experiments" / "0002-protokol-bektesta.md"
HOLDOUT_MONTHS = qid_mod.months_between("2025-07", "2025-12")


def run_id(key: str, sha: str) -> str:
    return f"p0002r{PROTOCOL_REVISION}-{sha}-theta{key}"


def train_path(data_dir: Path, key: str) -> Path:
    return sp.samples_dir(data_dir) / f"theta={key}_train.parquet"


def holdout_path(data_dir: Path, key: str) -> Path:
    return sp.samples_dir(data_dir) / f"theta={key}_test.parquet"


def load_train(data_dir: Path, key: str) -> pd.DataFrame:
    return pd.read_parquet(train_path(data_dir, key))


# ---------- отладка ----------


def dev_predictions(sample: pd.DataFrame) -> pd.DataFrame:
    """Отладочное разбиение внутри обучения: подгонка t0 ≤ 14.12.2024, проверка 01.01–14.06.2025."""
    fit = sample[sample["t0"] <= pd.Timestamp(bd.DEV_FIT_LAST)]
    valid = sample[sample["t0"] >= pd.Timestamp(bd.DEV_VALID_FIRST)]
    preds, _ = md.predict_all(valid, fit, bd.DEV_FIT_LAST)
    return preds


# ---------- открытие ----------


def build_holdout_data(data_dir: Path) -> None:
    """После замка: панель 07–12.2025 и события 06–12.2025 по данным до 31.12.2025."""
    lock.read(data_dir)  # без замка — FileNotFoundError: строить нельзя
    for month in HOLDOUT_MONTHS:
        rows = qid_mod.load_month(data_dir, month, bd.COUNTRIES)
        panel = qid_mod.build_panel(rows)
        problems = qid_mod.verify(rows, panel)
        if problems:
            raise RuntimeError(f"панель {month} не сошлась со снимками: {problems[:3]}")
        qid_mod.write_atomic(panel, bd.panel_path(data_dir, month))
    eligible = pe.eligibility(bd.read_presence(data_dir, bd.DATA_CUTOFF))
    thetas = pe.all_thetas(pe.thresholds(data_dir))
    for month in ["2025-06", *HOLDOUT_MONTHS]:
        pe.build_month(data_dir, month, thetas, eligible, bd.DATA_CUTOFF)


def predict_holdout(data_dir: Path, key: str, rid: str, record: dict) -> Path:
    """Выборка отложенного периода порога `key` и прогноз по модели, обученной на выборке обучения."""
    thetas = pe.all_thetas(pe.thresholds(data_dir))
    test = sp.build(data_dir, key, thetas[key], bd.DATA_CUTOFF, sp.SPLITS_HOLDOUT)
    qid_mod.write_atomic(test, holdout_path(data_dir, key))
    train = load_train(data_dir, key)
    preds, info = md.predict_all(test, train, bd.TRAIN_T0_LAST)
    out_dir = data_dir / "runs" / rid
    out_dir.mkdir(parents=True)
    preds.to_parquet(out_dir / "predictions.parquet", compression="zstd", index=False)
    run = {
        "run_id": rid,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": record["protocol"],
        "git_sha": record["git_sha"],
        "theta": key,
        "train": {"file": train_path(data_dir, key).name, "sha256": record["train_sha256"][key], "rows": len(train)},
        "holdout": {"file": holdout_path(data_dir, key).name, "sha256": rn.sha256_file(holdout_path(data_dir, key)),
                    "rows": len(test)},
        "model": {"class": "LogisticRegression", "params": logit.PARAMS, "features": md.NAMES,
                  "variants": md.VARIANTS},
        "fit": {k: v for k, v in info.items() if k != "coefficients"},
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


def open_holdout(
    data_dir: Path,
    git_state: Callable[[], tuple[str, bool]] = rn.git_state,
    build: Callable[[Path], None] = build_holdout_data,
    predict: Callable[[Path, str, str, dict], Path] = predict_holdout,
) -> list[Path]:
    """Открыть отложенный период 0002 один раз: замок → данные → четыре прогона."""
    sha, dirty = git_state()
    if dirty:
        raise RuntimeError("дерево git не чистое: открытие привязано к коммиту")
    if lock.is_open(data_dir):
        raise lock.HoldoutAlreadyOpened("отложенный период 0002 уже открыт")
    missing = [k for k in bd.KEYS if not train_path(data_dir, k).is_file()]
    if missing:
        raise FileNotFoundError(
            f"нет выборки обучения для порогов {missing}: python -m p0002.sample"
        )
    rids = {k: run_id(k, sha) for k in bd.KEYS}
    record = {
        "run_ids": rids,
        "git_sha": sha,
        "protocol": {"file": PROTOCOL_FILE.relative_to(ROOT).as_posix(), "revision": PROTOCOL_REVISION,
                     "sha256": rn.sha256_file(PROTOCOL_FILE)},
        "train_sha256": {k: rn.sha256_file(train_path(data_dir, k)) for k in bd.KEYS},
    }  # fmt: skip
    record = lock.open_period(data_dir, record)
    build(data_dir)
    return [predict(data_dir, k, rids[k], record) for k in bd.KEYS]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Прогон протокола 0002")
    ap.add_argument("--theta", choices=bd.KEYS, default="90")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true", help="отладка внутри обучения")
    mode.add_argument(
        "--official", action="store_true", help="ОТКРЫТИЕ отложенного периода (один раз)"
    )
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    if args.dev:
        from p0002 import report as rp

        preds = dev_predictions(load_train(data_dir, args.theta))
        sys.stdout.write(rp.dev_summary(preds, args.theta) + "\n")
        return 0
    for out in open_holdout(data_dir):
        sys.stdout.write(f"прогон записан: {out} (меры не считались)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
