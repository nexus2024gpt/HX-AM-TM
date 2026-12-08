"""Сводка по коридорам: лидерство страны, связь с размером, нестойкие пары, ранговая корреляция.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

import pandas as pd

from measure import corridors_report as rep


def table(rows: list[tuple[str, str, float, int, float, str]]) -> pd.DataFrame:
    """(a, b, lift, n_a, dir_share, status)."""
    return pd.DataFrame(
        [
            {
                "a": a, "b": b, "lift": lift, "n_a": n_a, "dir_share": share, "status": status,
                "k_ab": 10, "p_ab": 0.01, "p0": 0.005, "tau_median": 3.0, "p_dir": 0.5,
            }
            for a, b, lift, n_a, share, status in rows
        ]
    )  # fmt: skip


BIG_LEADS = [
    ("US", "BE", 4.0, 300_000, 0.7, "corridor"), ("BE", "US", 2.0, 30_000, 0.3, "corridor"),
    ("US", "DE", 3.0, 300_000, 0.6, "corridor"), ("DE", "US", 2.5, 100_000, 0.4, "no"),
    ("BE", "DE", 2.2, 30_000, 0.4, "corridor"), ("DE", "BE", 3.1, 100_000, 0.6, "corridor"),
]  # fmt: skip


def test_leadership_follows_size_in_a_constructed_case() -> None:
    ld = rep.leadership(table(BIG_LEADS))
    assert list(ld.index) == ["US", "DE", "BE"]  # лидерство по убыванию
    assert ld["lead"].is_monotonic_decreasing and ld["size"].is_monotonic_decreasing


def test_md_matrix_is_square_markdown() -> None:
    m = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["90", "200"], columns=["90", "200"])
    text = rep.md_matrix(m)
    assert text.splitlines()[0] == "| θ | 90 | 200 |" and "| 90 | 1.00 | 0.50 |" in text


def test_summary_lists_unstable_pairs_and_rank_correlation() -> None:
    a = table(BIG_LEADS)
    b = a.copy()
    b.loc[b["a"] == "DE", "status"] = "no"  # DE → BE перестала быть коридором при втором пороге
    text = rep.summary_markdown({"90": a, "500": b})
    assert "при **всех** порогах сразу: 4 из 6" in text
    assert "DE → BE" in text and "DE → US" in text
    assert "Спирмен" in text and "1.00" in text


def test_summary_without_tables() -> None:
    assert "не посчитаны" in rep.summary_markdown({})
