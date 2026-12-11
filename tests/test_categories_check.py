"""Ручная проверка разметки: подсчёт вердиктов и интервал Уилсона.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: вердикты собраны вручную.
"""

from __future__ import annotations

import pandas as pd
import pytest

from trends import categories_check as cc


def test_wilson_interval_known_value() -> None:
    p, lo, hi = cc.wilson(10, 100)
    assert p == 0.1
    assert lo == pytest.approx(0.0552, abs=1e-3) and hi == pytest.approx(0.1744, abs=1e-3)


def test_score_ignores_unclear_in_error_share() -> None:
    table = pd.DataFrame(
        {
            "verdict": ["ok", "ok", "wrong", "unclear", ""],
            "rule": ["class", "class", "P641", "class", "class"],
        }
    )
    text = cc.score(table)
    assert "верно 2, неверно 1, не решить 1" in text
    assert "33.3%" in text
