"""Контрастный разбор: знак «пришла − не пришла» по случаю, каталог «за / против» со знаковым критерием.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: строки случаев собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from cases import contrast as cc


def test_signs_and_catalog() -> None:
    rows = pd.DataFrame({
        "qid": ["Q1"] * 3 + ["Q2"] * 3 + ["Q3"] * 2,
        "t0": pd.to_datetime(["2024-01-01"] * 8),
        "category": ["спорт"] * 8,
        "y": [1, 0, 0, 1, 0, 0, 0, 0],  # у Q3 никто не пришёл — не случай для контраста
        "ext_language": [0.9, 0.1, 0.2, 0.8, 0.3, 0.1, 0.5, 0.5],
        "i4": [0.0, 0.1, 0.1, 0.2, 0.0, 0.0, 0.0, 0.0],
    })  # fmt: skip
    sg = cc.signs(rows, ("ext_language", "i4"))
    assert len(sg) == 2
    assert sg["ext_language"].tolist() == [1, 1]
    assert sg["i4"].tolist() == [-1, 1]
    cat = cc.catalog(sg, ("ext_language", "i4")).set_index("feature")
    assert cat.loc["ext_language", "за"] == 2 and cat.loc["ext_language", "против"] == 0
    assert cat.loc["i4", "p"] == 1.0
