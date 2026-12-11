"""Выборка «эпизод × цель» и I2: цели старта и вне наблюдения не входят, исход только в y, связь — своя и соседняя.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: эпизоды, присутствие и свойства собраны вручную.
"""

from __future__ import annotations

import pandas as pd
import pytest

from explain import world_sample as ws


def test_rows_skip_start_and_unobserved_targets() -> None:
    days = pd.date_range("2024-01-01", periods=40, name="day")
    present = pd.DataFrame({"DE": True, "FR": True, "PL": True}, index=days)
    present.loc["2024-01-05", "PL"] = False  # PL не наблюдалась в окне после t0
    ahead = ws.observed_ahead(present)
    episodes = pd.DataFrame({
        "qid": ["Q1"], "t0": [pd.Timestamp("2024-01-02")], "t0_countries": ["DE"], "t0_n_countries": [1],
        "t0_views_max": [500], "out_countries_14": ["FR"],
    })  # fmt: skip
    table = ws.rows(episodes, ("DE", "FR", "PL"), ahead)
    assert table["target"].tolist() == ["FR"]
    assert table["y"].tolist() == [1]


def test_i2_own_and_neighbor() -> None:
    table = pd.DataFrame({"qid": ["Q1", "Q1", "Q2"], "target": ["FR", "DE", "DE"]})
    claims = pd.DataFrame(
        [("Q1", "P17", "Q142"), ("Q2", "P27", "Q30")], columns=["qid", "prop", "value"]
    )
    out = ws.add_i2(
        table, claims, {"FR": "Q142", "DE": "Q183", "US": "Q30"}, {"DE": {"FR"}, "FR": {"DE"}}
    )
    assert out["i2_own"].tolist() == [1, 0, 0]
    assert out["i2_neighbor"].tolist() == [0, 1, 0]


def test_shrink_pulls_small_pairs_to_overall() -> None:
    import numpy as np

    k = np.array([0, 1, 50, 2])
    n = np.array([10, 10, 1000, 1000])
    r = ws.shrink(k, n)
    overall = k.sum() / n.sum()
    assert abs(r[1] - overall) < abs(0.1 - overall)  # 1 из 10 сжато к общей сильнее, чем 50 из 1000
    assert abs(r[2] - 0.05) < abs(r[1] - 0.1)


def test_external_rates_use_only_feature_period() -> None:
    table = pd.DataFrame({
        "qid": ["Q1", "Q2", "Q3"], "t0": pd.to_datetime(["2023-05-01", "2024-05-01", "2025-05-01"]),
        "t0_countries": ["DE", "DE", "DE"], "target": ["FR", "FR", "FR"], "y": [0, 1, 1],
    })  # fmt: skip
    out = ws.add_external(table, {"FR": {"DE"}}, {("DE", "FR"): 0.2})
    assert out["role"].tolist() == ["feature", "train", "test"]
    assert (
        out["ext_corridor"].nunique() == 1
    )  # частота пары — из одной строки 2023 (y = 0), исходы 2024–25 не входят
    assert out["ext_contig"].tolist() == [1, 1, 1]
    assert out["ext_language"].tolist() == [0.2, 0.2, 0.2]


def test_i1_i4_from_panel(tmp_path) -> None:
    from world import scope

    panel_dir = scope.world_dir(tmp_path) / "panel"
    panel_dir.mkdir(parents=True)
    days = pd.date_range("2023-12-20", "2024-01-09")
    rows = []
    for d in days:
        rows += [(d, "DE", "Qs", 60), (d, "DE", "Qx", 40), (d, "FR", "Qs", 20), (d, "FR", "Qx", 80)]
    panel = pd.DataFrame(rows, columns=["day", "country_code", "qid", "views"])
    panel[panel["day"] < "2024-01-01"].to_parquet(panel_dir / "month=2023-12.parquet")
    panel[panel["day"] >= "2024-01-01"].to_parquet(panel_dir / "month=2024-01.parquet")
    cats = pd.DataFrame({"qid": ["Qs", "Qx", "Qn"], "episode_start": pd.to_datetime(["2023-01-01"] * 3),
                         "category": ["спорт", "новости", "спорт"]})  # fmt: skip
    table = pd.DataFrame({"qid": ["Qn"], "target": ["DE"], "t0": [pd.Timestamp("2024-01-09")]})
    out = ws.add_i1_i4(table, cats, tmp_path, ("DE", "FR"))
    assert out["i1_lift"].item() == pytest.approx(
        0.6 - 0.4
    )  # DE 0,6 спорта против средней (0,6 + 0,2) / 2
    assert out["i4"].item() == pytest.approx(0.6 - 0.4)  # то же за 2023 (дни до 01.01.2024)
