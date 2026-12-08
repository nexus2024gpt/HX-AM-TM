"""Протокол 0002: открытие периода один раз (замок до данных), оценка один раз, правило вердикта §9.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: выборки собраны генератором, этапы конвейера подменены.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from test_p0002_model import make_sample

from p0002 import bounds as bd
from p0002 import lock
from p0002 import report as rp
from p0002 import run as pr


def write_train(data_dir) -> None:
    pr.train_path(data_dir, "90").parent.mkdir(parents=True, exist_ok=True)
    for k in bd.KEYS:
        make_sample(3000).to_parquet(pr.train_path(data_dir, k), index=False)


def clean():
    return ("abc1234", False)


def test_opening_refuses_dirty_tree_and_creates_no_lock(tmp_path) -> None:
    write_train(tmp_path)
    with pytest.raises(RuntimeError):
        pr.open_holdout(tmp_path, git_state=lambda: ("abc1234", True), build=lambda d: None,
                        predict=lambda *a: None)  # fmt: skip
    assert not lock.is_open(tmp_path)


def test_lock_is_created_before_any_holdout_data(tmp_path) -> None:
    write_train(tmp_path)
    seen = []

    def build(data_dir):
        seen.append(lock.is_open(data_dir))
        raise OSError("сбой после замка")

    with pytest.raises(OSError):
        pr.open_holdout(tmp_path, git_state=clean, build=build, predict=lambda *a: None)
    assert seen == [True]  # данные отложенного периода строятся только при замке
    with pytest.raises(lock.HoldoutAlreadyOpened):  # сбой после замка — тоже открытие
        pr.open_holdout(tmp_path, git_state=clean, build=lambda d: None, predict=lambda *a: None)


def test_lock_records_runs_and_hashes(tmp_path) -> None:
    write_train(tmp_path)
    calls = []
    pr.open_holdout(tmp_path, git_state=clean, build=lambda d: None,
                    predict=lambda d, k, rid, rec: calls.append(rid))  # fmt: skip
    rec = lock.read(tmp_path)
    assert rec["run_ids"]["90"] == "p0002r2-abc1234-theta90" and sorted(calls) == sorted(
        rec["run_ids"].values()
    )
    assert set(rec["train_sha256"]) == set(bd.KEYS) and len(rec["protocol"]["sha256"]) == 64


def test_holdout_data_cannot_be_built_without_lock(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        pr.build_holdout_data(tmp_path)


def test_dev_split_stays_inside_training() -> None:
    s = make_sample(6000)
    preds = pr.dev_predictions(s)
    assert preds["t0"].min() >= pd.Timestamp("2025-01-01") and preds["t0"].max() <= pd.Timestamp(
        "2025-06-14"
    )


# ---------- оценка и вердикт ----------


def fake_preds(n: int = 4000, edge: float = 0.0, seed: int = 3) -> pd.DataFrame:
    """Прогнозы: модель лучше б5/б6 на `edge` (доля шума, которую она «знает»)."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2025-07-01") + pd.to_timedelta(rng.integers(0, 168, n), unit="D")
    truth = rng.beta(1, 60, n)
    y = (rng.random(n) < truth).astype(int)
    base = np.full(n, truth.mean())
    model = (1 - edge) * base + edge * truth
    df = pd.DataFrame({"qid": [f"Q{i}" for i in range(n)], "b": "DE", "a": "FR", "t0": t0, "d": t0, "y": y,
                       "tau": np.where(y == 1, 3.0, np.nan)})  # fmt: skip
    df["p_model"] = df["p_model_raw"] = model
    for i in range(1, 7):
        df[f"p_base{i}"] = base
    df["p_base5_raw"] = df["p_base6_raw"] = base
    return df


def test_rule_needs_both_b5_and_b6_with_positive_lower_bound() -> None:
    good = rp.score_predictions(
        fake_preds(edge=0.9), pd.DataFrame(columns=["a", "b", "tau"]), n_boot=200
    )
    assert good["criteria"]["corridors_work"]
    tie = rp.score_predictions(
        fake_preds(edge=0.0), pd.DataFrame(columns=["a", "b", "tau"]), n_boot=200
    )
    assert not tie["criteria"]["corridors_work"]
    skill = {f"vs_{i}": {"skill": 0.01, "lo": 0.001} for i in range(1, 7)}
    assert rp.corridors_work(skill)
    skill["vs_6"]["lo"] = -0.0001  # точка > 0, но интервал касается нуля
    assert not rp.corridors_work(skill)


def test_verdict_words() -> None:
    def s(ok):
        return {"criteria": {"corridors_work": ok}}

    assert rp.verdict({k: s(True) for k in bd.KEYS})["verdict"] == "supported"
    assert rp.verdict({k: s(False) for k in bd.KEYS})["verdict"] == "stop"
    assert rp.verdict({"90": s(True), "200": s(False)})["verdict"] == "not_robust"


def opened_run(tmp_path):
    rid = "p0002r2-abc1234-theta90"
    lock.open_period(tmp_path, {"run_ids": {"90": rid}})
    samples = tmp_path / "derived" / "p0002" / "samples"
    samples.mkdir(parents=True)
    make_sample(2000).to_parquet(samples / "theta=90_train.parquet", index=False)
    holdout = samples / "theta=90_test.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(holdout, index=False)
    out = tmp_path / "runs" / rid
    out.mkdir(parents=True)
    fake_preds(edge=0.5).to_parquet(out / "predictions.parquet", index=False)
    from forecast import run as rn

    run = {"train": {"file": "theta=90_train.parquet"},
           "holdout": {"file": holdout.name, "sha256": rn.sha256_file(holdout)}}  # fmt: skip
    (out / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return rid, holdout


def test_scoring_happens_once_and_only_for_locked_runs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rp, "N_BOOT", 50)
    rid, _ = opened_run(tmp_path)
    with pytest.raises(PermissionError):
        rp.score_run(tmp_path, "p0002r2-zzz9999-theta90")
    rp.score_run(tmp_path, rid)
    assert (tmp_path / "runs" / rid / "scores.json").is_file()
    with pytest.raises(FileExistsError):
        rp.score_run(tmp_path, rid)


def test_scoring_refuses_changed_holdout_sample(tmp_path) -> None:
    rid, holdout = opened_run(tmp_path)
    pd.DataFrame({"x": [2]}).to_parquet(holdout, index=False)
    with pytest.raises(RuntimeError):
        rp.score_run(tmp_path, rid)
