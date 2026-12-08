"""Оценка прогона: критерии протокола, окна, вердикт, один заход, целостность, отладочный режим.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from explain import features as ft
from forecast import run as rn
from ledger import report as rp
from ledger import score as sc
from tests.test_backtest import make_sample

TRAIN_END = date(2024, 12, 31)


def scored(seed: int = 4):
    s = make_sample(seed=seed)
    preds, _ = rn.fit_and_predict(s, s["split"] == "train", s["split"] == "test", TRAIN_END)
    train_pos = s[(s["split"] == "train") & (s["y"] == 1)][["a", "b", "tau"]]
    return s, preds, train_pos, rp.score_predictions(preds, train_pos, n_boot=100)


def test_score_predictions_structure_and_windows() -> None:
    _, preds, _, out = scored()
    assert out["rows"] == len(preds) and out["positives"] == int(preds["y"].sum())
    assert set(out["forecasters"]) == set(rp.FORECASTERS)
    assert list(out["windows"]) == [
        "2025-01",
        "2025-02",
        "2025-03",
        "2025-04",
        "2025-05",
        "2025-06",
    ]
    assert sum(w["rows"] for w in out["windows"].values()) == len(preds)
    assert set(out["criteria"]) == {
        "A_brier_skill_all_baselines",
        "B_top_n_every_window",
        "success",
    }
    assert "tau_crps" in out and out["tau_crps"]["n"] == out["positives"]


def test_skill_in_the_report_equals_the_hand_computed_value() -> None:
    _, preds, _, out = scored()
    y = preds["y"].to_numpy()
    manual = sc.skill(
        sc.brier(preds["p_model"].to_numpy(), y), sc.brier(preds["p_base1"].to_numpy(), y)
    )
    assert abs(out["skill"]["vs_1"]["skill"] - manual) < 1e-12
    lo, hi = out["skill"]["vs_1"]["lo"], out["skill"]["vs_1"]["hi"]
    assert lo <= out["skill"]["vs_1"]["skill"] <= hi


def test_criterion_a_needs_every_baseline() -> None:
    _, preds, train_pos, _ = scored()
    worse = preds.copy()
    worse["p_model"] = worse[
        "p_base2"
    ]  # модель совпала с одним базовым уровнем → скилл против него 0
    out = rp.score_predictions(worse, train_pos, n_boot=50)
    assert out["skill"]["vs_2"]["skill"] == 0.0
    assert out["criteria"]["A_brier_skill_all_baselines"] is False


def test_criterion_b_requires_every_window_to_beat_the_base_rate() -> None:
    rng = np.random.default_rng(0)
    months = pd.date_range("2025-01-01", periods=180, freq="D")
    n = 3000
    preds = pd.DataFrame(
        {
            "t0": months[rng.integers(0, len(months), n)],
            "a": "US", "b": "GB", "tau": 3.0,
            "y": (rng.random(n) < 0.02).astype(int),
        }
    )  # fmt: skip
    preds["p_model"] = np.where(preds["y"] == 1, 0.9, 0.01)  # идеальное ранжирование
    for name in rp.BASELINES:
        preds[name] = 0.02
    train_pos = pd.DataFrame({"a": ["US"] * 50, "b": ["GB"] * 50, "tau": [3] * 50})
    ok = rp.score_predictions(preds, train_pos, n_boot=50)
    assert ok["criteria"]["B_top_n_every_window"] is True
    # в одном из окон положительных нет → точность 0 не выше частоты 0 → критерий Б не выполнен
    broken = preds.copy()
    broken.loc[broken["t0"].dt.month == 3, "y"] = 0
    bad = rp.score_predictions(broken, train_pos, n_boot=50)
    assert bad["windows"]["2025-03"]["top_n_beats_base"] is False
    assert bad["criteria"]["B_top_n_every_window"] is False


def test_verdict_statuses() -> None:
    def case(flags: dict[str, bool]) -> dict:
        return {k: {"criteria": {"success": v}} for k, v in flags.items()}

    assert (
        rp.verdict(case({"90": True, "200": True, "500": True, "rel90": True}))["status"]
        == "supported"
    )
    assert (
        rp.verdict(case({"90": False, "200": False, "500": False, "rel90": False}))["status"]
        == "stop"
    )
    assert (
        rp.verdict(case({"90": True, "200": False, "500": True, "rel90": True}))["status"]
        == "not_robust"
    )


def test_markdown_has_tables_and_no_nan() -> None:
    _, _, _, out = scored()
    text = rp.render_markdown(out, "Проверка")
    for heading in (
        "Меры по прогнозистам",
        "Брайер-скилл",
        "Скользящие окна",
        "CRPS лага",
        "Калибровка",
        "Критерии протокола",
    ):
        assert heading in text
    assert "nan" not in text.lower()
    assert (
        "supported" in rp.verdict_markdown({"90": out, "200": out, "500": out, "rel90": out})
        or "stop" in rp.verdict_markdown({"90": out})
        or "not_robust" in rp.verdict_markdown({"90": out})
    )


# ---------- один заход и целостность ----------


def prepare_run(tmp_path, monkeypatch, sha: str = "abc1234"):
    ft.samples_dir(tmp_path).mkdir(parents=True, exist_ok=True)
    make_sample().to_parquet(ft.samples_dir(tmp_path) / "theta=90.parquet", index=False)
    monkeypatch.setattr(rn, "git_state", lambda: (sha, False))
    return rn.official_run(tmp_path, "90")


def test_score_run_writes_files_once(tmp_path, monkeypatch) -> None:
    run_dir = prepare_run(tmp_path, monkeypatch)
    rp.score_run(tmp_path, run_dir.name)
    scores = json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))
    assert scores["run_id"] == run_dir.name and scores["theta"] == "90" and "scored_at" in scores
    assert (run_dir / "report.md").read_text(encoding="utf-8").startswith("# Оценка прогона")
    with pytest.raises(FileExistsError):
        rp.score_run(tmp_path, run_dir.name)  # период проверки оценивается один раз


def test_score_run_refuses_when_the_sample_changed(tmp_path, monkeypatch) -> None:
    run_dir = prepare_run(tmp_path, monkeypatch)
    path = ft.samples_dir(tmp_path) / "theta=90.parquet"
    changed = pd.read_parquet(path)
    changed.loc[changed.index[0], "log_views_d"] += 1.0
    changed.to_parquet(path, index=False)
    with pytest.raises(RuntimeError):
        rp.score_run(tmp_path, run_dir.name)
    assert not (run_dir / "scores.json").exists()


# ---------- отладочный режим не заходит в проверку ----------


def test_dev_report_ignores_test_rows(tmp_path) -> None:
    s = make_sample()
    ft.samples_dir(tmp_path).mkdir(parents=True)
    s.to_parquet(ft.samples_dir(tmp_path) / "theta=90.parquet", index=False)
    first = rp.dev_report(tmp_path, "90")
    flipped = s.copy()
    mask = flipped["split"] == "test"
    flipped.loc[mask, "y"] = 1 - flipped.loc[mask, "y"]
    other = tmp_path / "other"
    ft.samples_dir(other).mkdir(parents=True)
    flipped.to_parquet(ft.samples_dir(other) / "theta=90.parquet", index=False)
    assert rp.dev_report(other, "90") == first
    assert first.startswith("# [отладка внутри обучения] θ = 90")


# ---------- таблицы «после открытия» ----------


def test_hindsight_and_weekly_tables_are_marked_as_added_after_opening() -> None:
    _, preds, _, out = scored()
    h = rp.hindsight_markdown({"90": preds})
    assert "после открытия проверки" in h and "| 90 |" in h and "r(1 − r)" in h
    w = rp.weekly_markdown({"90": preds}, {"90": out})
    assert "после открытия проверки" in w and w.count("| 90 |") == 3  # по строке на базовый уровень
    assert "касается 0" in w and "nan" not in (h + w).lower()
