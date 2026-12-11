"""η_c (К7): на синтетической панели с известной точкой срыва вывода η_c восстанавливается для трёх видов порчи.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: страна × день × страница с заданными просмотрами.
"""

from __future__ import annotations

import pandas as pd

from measure import robustness as rb


def _panel() -> pd.DataFrame:
    views = [1000, 800, 600, 400, 150, 120, 100]  # страница «p» — пятая по просмотрам
    rows = [("XX", 0, f"q{k}", v) for k, v in enumerate(views)]
    rows[4] = ("XX", 0, "p", 150)
    return pd.DataFrame(rows, columns=["country", "day", "page", "views"])


def _p_present(panel: pd.DataFrame) -> bool:
    return bool((panel["page"] == "p").any())


def test_depth_breaks_below_rank() -> None:
    curve = rb.eta_c(_p_present, _panel(), "depth", [50, 10, 5, 4, 2], n_rep=1)
    assert curve.hold == (1.0, 1.0, 1.0, 0.0, 0.0)
    assert curve.eta_c == 5


def test_noise_breaks_at_known_sigma() -> None:
    # P(150 + N(0, σ) ≥ 90) = Φ(60 / σ): σ = 30 → 0,977 (держится), σ = 60 → 0,841 (< 0,9 — срыв)
    curve = rb.eta_c(_p_present, _panel(), "noise", [10, 30, 60, 120], n_rep=400, seed=1)
    assert curve.eta_c == 30
    assert curve.hold[2] < rb.HOLD <= curve.hold[1]


def test_ceil_keeps_presence_and_none_when_claim_fails_at_once() -> None:
    assert rb.eta_c(_p_present, _panel(), "ceil", [10, 100, 1000], n_rep=1).eta_c == 1000

    def p_at_most_200(panel: pd.DataFrame) -> bool:
        return bool((panel.loc[panel["page"] == "p", "views"] <= 200).all())

    assert rb.eta_c(p_at_most_200, _panel(), "ceil", [1000], n_rep=1).eta_c is None


def test_corruption_leaves_panel_untouched() -> None:
    panel = _panel()
    before = panel.copy()
    rb.eta_c(_p_present, panel, "noise", [50], n_rep=3)
    rb.eta_c(_p_present, panel, "ceil", [100], n_rep=1)
    pd.testing.assert_frame_equal(panel, before)
