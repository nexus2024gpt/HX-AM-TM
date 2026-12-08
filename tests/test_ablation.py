"""Абляция: на синтетике сигнал только в стране цели → вариант «только страны» даёт почти весь скилл;
строки проверки (test) в расчёт не входят.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

import numpy as np

from forecast import ablation as ab
from tests.test_backtest import make_sample


def test_ablation_table_has_all_variants_and_ignores_test_rows() -> None:
    s = make_sample(n_train=9000, n_test=300)
    table = ab.ablate(s)
    assert list(table["вариант"]) == [
        "полная модель", "только страны (источник, цель, n_origin)", "без стран (всё остальное)",
        "только коридор (corr_*)", "частота по стране цели за 180 дней",
    ]  # fmt: skip
    flipped = s.copy()
    flipped.loc[flipped["split"] == "test", "y"] = 1 - flipped.loc[flipped["split"] == "test", "y"]
    assert np.allclose(ab.ablate(flipped).iloc[:, 1:].to_numpy(), table.iloc[:, 1:].to_numpy())


def test_signal_in_corr_p_shows_up_in_the_corridor_variant() -> None:
    table = ab.ablate(make_sample(n_train=12000, n_test=300)).set_index("вариант")
    assert table.loc["только коридор (corr_*)", "AUC"] > 0.6  # в синтетике y зависит от corr_p
    assert 0 < ab.share_of_full(table.reset_index(), "только коридор (corr_*)") < 1.5
