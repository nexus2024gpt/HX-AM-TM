"""База случаев: пороги из данных, типы по правилу, отбор поровну на клетку.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: эпизоды собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from cases import select as cs


def _reg() -> pd.DataFrame:
    return pd.DataFrame({
        "out_n_countries_14": [0, 0, 0, 1, 1, 2, 10, 0],
        "out_n_countries_all": [1, 4, 1, 2, 2, 3, 13, 2],  # включая страну старта
        "t0_n_countries": [1, 1, 1, 1, 1, 1, 1, 2],
        "t0_views_max": [5000, 400, 50, 800, 1000, 900, 9000, 3000],
    })  # fmt: skip


def test_types_by_rule() -> None:
    reg = _reg()
    th = cs.thresholds(reg)
    assert th["local_min_views"] == 950.0  # медиана старта у ушедших: 800, 1000, 900, 9000
    types = cs.case_type(reg, th).tolist()
    assert types[0] == "локальная"  # не ушёл, сильный старт
    assert types[1] == "запоздалая"
    assert pd.isna(types[2])  # не ушёл, но слабый старт — не случай
    assert types[6] == "широкая"
    assert types[7] == "локальная"  # общий старт двух стран, дальше никуда


def test_select_equal_per_cell() -> None:
    table = pd.DataFrame(
        {"category": ["a"] * 30 + ["b"] * 5, "case_type": ["широкая"] * 35, "x": range(35)}
    )
    chosen = cs.select(table, per_cell=10)
    assert chosen.groupby("category").size().to_dict() == {"a": 10, "b": 5}
