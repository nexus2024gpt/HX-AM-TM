"""Бэктест: базовые уровни, модель, запрет подглядывания в проверку, запись прогона.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: выборка собрана генератором с фиксированным зерном.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from explain import features as ft
from forecast import baselines as bl
from forecast import logit
from forecast import run as rn

TRAIN_END = date(2024, 12, 31)


def make_sample(n_train: int = 6000, n_test: int = 2000, seed: int = 4) -> pd.DataFrame:
    """Выборка с заложенным сигналом: цель зависит от corr_p и от страны цели GB; сильный дрейф уровня."""
    rng = np.random.default_rng(seed)
    cols = ft.COUNTRIES

    def part(n: int, first: str, last: str, split: str, level: float) -> pd.DataFrame:
        days = pd.date_range(first, last, freq="D")
        t0 = days[rng.integers(0, len(days), size=n)]
        b = rng.choice(cols, size=n)
        a = rng.choice(cols, size=n)
        corr_p = rng.beta(1, 25, size=n)
        logit_p = np.log(level / (1 - level)) + 25 * (corr_p - 0.04) + 0.8 * (b == "GB")
        y = (rng.random(n) < 1 / (1 + np.exp(-logit_p))).astype(int)
        df = pd.DataFrame(
            {
                "qid": [f"Q{i}" for i in range(n)], "b": b, "split": split, "t0": t0, "d": t0,
                "y": y, "tau": np.where(y == 1, 3.0, np.nan), "a": a,
                "n_origin": rng.choice([1, 2, 3, 4], size=n, p=[0.9, 0.07, 0.02, 0.01]),
                "log_views_d": rng.normal(5, 1, n), "log_views_T": rng.normal(5, 1, n),
                "growth": rng.lognormal(0, 0.3, n), "n_projects_d": rng.integers(1, 5, n).astype(float),
                "corr_p": corr_p, "corr_n": rng.integers(0, 5000, n), "corr_tau_mean": rng.uniform(1, 6, n),
            }
        )  # fmt: skip
        for c in cols:
            df[f"from_{c}"] = (df["a"] == c).astype("int8")
            df[f"to_{c}"] = (df["b"] == c).astype("int8")
        return df

    train = part(n_train, "2023-03-06", "2024-12-17", "train", 0.02)
    test = part(n_test, "2025-01-01", "2025-06-16", "test", 0.01)
    return pd.concat([train, test], ignore_index=True)


def masks(s: pd.DataFrame):
    return s["split"] == "train", s["split"] == "test"


# ---------- базовые уровни ----------


def test_constant_uses_only_the_last_180_days_of_training() -> None:
    s = make_sample()
    train = s[s["split"] == "train"].copy()
    train.loc[train["t0"] < "2024-07-05", "y"] = 1  # ранний период — сплошные единицы
    train.loc[train["t0"] >= "2024-07-05", "y"] = 0
    assert bl.constant_rate(train, TRAIN_END) == 0.0


def test_rate_by_origin_classes_and_fallback() -> None:
    s = make_sample()
    train = s[s["split"] == "train"].copy()
    recent = train["t0"] >= "2024-07-05"
    train.loc[recent, "n_origin"] = 1  # в последнем окне нет строк с n_origin ≥ 2
    table = bl.rate_by_origin(train, TRAIN_END)
    assert set(table) == {1, 2, 3}
    overall = float(train[recent]["y"].mean())
    assert table[2] == overall and table[3] == overall  # редкий класс — общая частота


def test_baseline3_is_the_corridor_frequency_as_is() -> None:
    s = make_sample()
    train, test = s[s["split"] == "train"], s[s["split"] == "test"]
    preds = bl.predict_all(test, train, TRAIN_END)
    assert np.allclose(preds["p_base3"], np.clip(test["corr_p"].to_numpy(), bl.EPS, 1 - bl.EPS))
    assert set(preds) == {"p_base1", "p_base2", "p_base3"}


# ---------- модель и запрет подглядывания ----------


def test_model_learns_the_planted_signal() -> None:
    s = make_sample()
    train_mask, test_mask = masks(s)
    preds, info = rn.fit_and_predict(s, train_mask, test_mask, TRAIN_END)
    assert list(info["coefficients"])[:-1] == logit.NAMES  # порядок и состав признаков
    assert info["coefficients"]["corr_p"] > 0 and info["coefficients"]["to_GB"] > 0
    from ledger import score as sc

    assert sc.auc(preds["p_model"].to_numpy(), preds["y"].to_numpy()) > 0.65


def test_test_labels_never_influence_predictions() -> None:
    s = make_sample()
    train_mask, test_mask = masks(s)
    a, _ = rn.fit_and_predict(s, train_mask, test_mask, TRAIN_END)
    changed = s.copy()
    rng = np.random.default_rng(99)
    changed.loc[test_mask, "y"] = rng.integers(
        0, 2, size=int(test_mask.sum())
    )  # цель проверки подменена
    b, _ = rn.fit_and_predict(changed, train_mask, test_mask, TRAIN_END)
    for col in ("p_model", "p_base1", "p_base2", "p_base3"):
        assert np.array_equal(a[col].to_numpy(), b[col].to_numpy()), (
            f"{col} зависит от цели проверки"
        )


def test_fit_needs_both_classes() -> None:
    s = make_sample()
    train = s[s["split"] == "train"].copy()
    train["y"] = 0
    with pytest.raises(ValueError):
        logit.fit(train)


# ---------- запись прогона ----------


def write_sample(tmp_path, s: pd.DataFrame) -> None:
    ft.samples_dir(tmp_path).mkdir(parents=True)
    s.to_parquet(ft.samples_dir(tmp_path) / "theta=90.parquet", index=False)


def test_official_run_writes_predictions_and_audit_files(tmp_path, monkeypatch) -> None:
    write_sample(tmp_path, make_sample())
    monkeypatch.setattr(rn, "git_state", lambda: ("abc1234", False))
    out = rn.official_run(tmp_path, "90")
    assert out.name == "p0001r3-abc1234-theta90"
    preds = pd.read_parquet(out / "predictions.parquet")
    assert list(preds.columns) == [
        "qid",
        "b",
        "t0",
        "a",
        "y",
        "tau",
        "p_model",
        "p_base1",
        "p_base2",
        "p_base3",
    ]
    assert set(
        pd.read_parquet(ft.samples_dir(tmp_path) / "theta=90.parquet").query("split == 'test'")[
            "qid"
        ]
    ) == set(preds["qid"])  # только проверочные строки
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert (
        run["scored"] is False and run["git_sha"] == "abc1234" and run["protocol"]["revision"] == 3
    )
    assert len(run["input"]["sha256"]) == 64 and len(run["protocol"]["sha256"]) == 64
    assert "intercept" in json.loads((out / "model.json").read_text(encoding="utf-8"))


def test_official_run_refuses_dirty_tree_and_overwrite(tmp_path, monkeypatch) -> None:
    write_sample(tmp_path, make_sample(1500, 500))
    monkeypatch.setattr(rn, "git_state", lambda: ("abc1234", True))
    with pytest.raises(RuntimeError):
        rn.official_run(tmp_path, "90")
    monkeypatch.setattr(rn, "git_state", lambda: ("abc1234", False))
    rn.official_run(tmp_path, "90")
    with pytest.raises(FileExistsError):
        rn.official_run(tmp_path, "90")  # тот же run_id — не перезаписывается


def test_repeated_run_gives_identical_numbers(tmp_path, monkeypatch) -> None:
    write_sample(tmp_path, make_sample(1500, 500))
    s = make_sample(1500, 500)
    train_mask, test_mask = masks(s)
    a, _ = rn.fit_and_predict(s, train_mask, test_mask, TRAIN_END)
    b, _ = rn.fit_and_predict(s, train_mask, test_mask, TRAIN_END)
    pd.testing.assert_frame_equal(a, b)


def test_dev_validation_never_touches_test_rows(tmp_path) -> None:
    s = make_sample()
    write_sample(tmp_path, s)
    a = rn.dev_validate(tmp_path, "90")
    s2 = s.copy()
    s2.loc[s2["split"] == "test", "y"] = 1 - s2.loc[s2["split"] == "test", "y"]
    write_sample(tmp_path / "again", s2)
    b = rn.dev_validate(tmp_path / "again", "90")
    assert a == b  # перевёрнутая цель проверки не меняет ни одной цифры
