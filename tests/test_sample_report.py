"""Сводка по выборке: на строках проверки считается только число строк; всплески и дрейф находятся кодом.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

import pandas as pd

from explain import sample_report as sr


def make_sample(spike_y: float = 0.5) -> pd.DataFrame:
    rows = []
    days = pd.date_range("2024-01-01", periods=40, freq="D")
    for i, d in enumerate(days):
        y_rate = spike_y if i == 20 else 0.01
        for j in range(1500):
            rows.append({"t0": d, "split": "train", "y": int(j < 1500 * y_rate), "b": "BE", "a": "DE",
                         "n_origin": 1, "corr_n": 5, "log_views_d": 1.0, "log_views_T": 1.0,
                         "growth": 1.0, "n_projects_d": 1.0, "corr_p": 0.1, "corr_tau_mean": 2.0})  # fmt: skip
    test = [{**rows[0], "split": "test", "y": 1} for _ in range(10)]
    return pd.DataFrame(rows + test)


def test_summary_reports_spike_day_and_hides_test_target() -> None:
    text = sr.summary_markdown({"90": make_sample()})
    assert "2024-01-21" in text  # день-всплеск найден
    assert "проверка: строк (y не смотрим)" in text and "| 10 |" in text
    # частота y на проверке нигде не выводится: все проценты в таблице размеров — про обучение
    head = text.split("## Дрейф")[0]
    assert head.count("%") == 1


def test_summary_without_samples() -> None:
    assert "не построена" in sr.summary_markdown({})
