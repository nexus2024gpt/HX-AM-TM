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


def test_age_table_uses_a_fixed_boundary_and_only_training_rows() -> None:
    assert sr.OLD_QID_BOUNDARY == 100_000_000  # граница зафиксирована до расчёта и не подбирается
    rows = []
    for month, y_old, y_new in (
        ("2024-01", 0.05, 0.01),
        ("2024-02", 0.04, 0.01),
        ("2024-03", 0.02, 0.01),
    ):
        for i in range(400):
            old = i % 2 == 0
            rows.append({
                "qid": "Q500" if old else "Q130000000", "split": "train",
                "t0": pd.Timestamp(f"{month}-10"), "y": int(i % 100 < (y_old if old else y_new) * 200),
            })  # fmt: skip
    rows.append({"qid": "Q500", "split": "test", "t0": pd.Timestamp("2025-02-01"), "y": 1})
    text = sr.age_markdown(pd.DataFrame(rows))
    assert "зафиксирована до расчёта" in text and "2025-02" not in text  # проверка не читается
    assert "| 2024-01 |" in text and "старые" in text and "новые" in text


def test_origin_table_separates_us_source_rows() -> None:
    rows = []
    for q_start, a, y in (
        ("2023-02-01", "BE", 1),
        ("2023-05-01", "BE", 0),
        ("2024-02-01", "US", 0),
        ("2024-03-01", "BE", 1),
    ):
        for i in range(10):
            rows.append(
                {"split": "train", "t0": pd.Timestamp(q_start), "a": a, "y": y if i < 5 else 0}
            )
    rows.append({"split": "test", "t0": pd.Timestamp("2025-02-01"), "a": "US", "y": 1})
    text = sr.origin_markdown(pd.DataFrame(rows))
    assert "| 2023Q1 | — |" in text  # до появления США как источника доли нет
    assert "| 2024Q1 | 50% |" in text and "2025" not in text  # проверка не читается


def test_second_age_boundary_is_by_date_and_later_than_the_proxy() -> None:
    from explain import sample_report as sr

    # граница по дате (начало данных 06.02.2023) позже грубого прокси; обе заданы до расчёта цели
    assert sr.DATA_START_QID_BOUNDARY > sr.OLD_QID_BOUNDARY
    assert sr.DATA_START_QID_BOUNDARY == 116_691_000
