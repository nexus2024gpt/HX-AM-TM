"""Повестка до t0: доля цели и средняя по странам — среднее дневных долей за окно; день t0 не входит.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: дневные просмотры по ключам собраны вручную.
"""

from __future__ import annotations

import pandas as pd
import pytest

from explain import agenda as ag


def test_share_and_avg_before_t0_only() -> None:
    t0 = pd.Timestamp("2024-01-10")
    days = [t0 - pd.Timedelta(days=k) for k in range(1, ag.WINDOW + 1)]
    key_views = pd.DataFrame(
        [("DE", d, "K", 30) for d in days]
        + [("FR", d, "K", 10) for d in days]
        + [("DE", t0, "K", 10_000)],  # день t0 — не в окне
        columns=["country_code", "day", "key", "views"],
    )
    totals = pd.DataFrame(
        [("DE", d, 100) for d in days] + [("FR", d, 100) for d in days] + [("DE", t0, 10_000)],
        columns=["country_code", "day", "views"],
    )
    rows = pd.DataFrame({"target": ["DE"], "t0": [t0], "cls": ["K"]})
    out = ag.agenda(rows, "cls", key_views, totals, n_countries=2)
    assert out["share"].item() == pytest.approx(0.30)
    assert out["avg"].item() == pytest.approx(0.20)  # (0,30 + 0,10) / 2


def test_rarest_class_with_minimum() -> None:
    universe = pd.Index([f"Q{i}" for i in range(30)])
    p31 = pd.DataFrame(
        [(q, "Q5") for q in universe] + [(q, "Qclub") for q in universe[:25]] + [("Q0", "Qrare")],
        columns=["qid", "value"],
    )
    cls = ag.rarest_class(p31, universe)
    assert cls["Q0"] == "Qclub"  # Qrare — у одного явления, повестки не образует
    assert cls["Q29"] == "Q5"
