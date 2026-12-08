"""Панель по QID: сумма по разделам, число разделов, сверка со снимками, границы месяца.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from collect import wikimedia as wm
from identity import qid as q


def snapshot(tmp_path, day: date, rows: list[tuple[str, str, int, str, int]]) -> None:
    """rows: (страна, раздел, page_id, QID, просмотры)."""
    df = pd.DataFrame(rows, columns=["country_code", "project", "page_id", "qid", "views"])
    df["views"] = df["views"].astype("int32")
    wm.write_parquet_atomic(df, wm.snapshot_path(tmp_path, day))
    wm.Manifest(tmp_path).add(wm.ManifestRow(day=day.isoformat(), status="ok", rows_kept=len(df)))


ROWS = [
    ("BE", "nl.wikipedia", 1, "Q1", 150),
    ("BE", "en.wikipedia", 2, "Q1", 120),  # то же явление в другом разделе
    ("BE", "en.wikipedia", 3, "Q1", 100),  # и вторая страница того же QID в том же разделе
    ("BE", "nl.wikipedia", 4, "Q2", 95),
    ("NL", "nl.wikipedia", 5, "Q1", 200),
    ("DE", "de.wikipedia", 6, "Q9", 300),  # страна вне выборки
]


def test_views_summed_over_projects_and_counted(tmp_path) -> None:
    snapshot(tmp_path, date(2024, 3, 1), ROWS)
    rows = q.load_month(tmp_path, "2024-03", ("BE", "NL"))
    panel = q.build_panel(rows).set_index(["country_code", "qid"])
    be1 = panel.loc[("BE", "Q1")]
    assert (be1["views"], be1["n_projects"], be1["n_rows"]) == (370, 2, 3)
    assert panel.loc[("NL", "Q1"), "views"] == 200
    assert ("DE", "Q9") not in panel.index
    assert q.verify(rows, q.build_panel(rows)) == []


def test_verify_catches_lost_rows() -> None:
    rows = pd.DataFrame(
        {
            "day": pd.Timestamp("2024-03-01"),
            "country_code": "BE",
            "project": ["a", "b"],
            "qid": "Q1",
            "views": [100, 100],
        }
    )
    panel = q.build_panel(rows)
    panel.loc[0, "n_rows"] = 1
    assert any("слито строк" in p for p in q.verify(rows, panel))
    panel.loc[0, "views"] = 1
    assert any("сумма просмотров" in p for p in q.verify(rows, panel))


def test_build_month_writes_file_only_when_verified(tmp_path) -> None:
    snapshot(tmp_path, date(2024, 3, 1), ROWS)
    snapshot(tmp_path, date(2024, 3, 2), ROWS)
    n, problems = q.build_month(tmp_path, "2024-03", ("BE", "NL"))
    assert problems == [] and n == 2 * 3  # (BE,Q1) (BE,Q2) (NL,Q1) за два дня
    saved = pd.read_parquet(q.panel_path(tmp_path, "2024-03"))
    assert list(saved.columns) == ["day", "country_code", "qid", "views", "n_projects", "n_rows"]
    assert saved["day"].nunique() == 2


def test_days_without_ok_status_are_skipped(tmp_path) -> None:
    snapshot(tmp_path, date(2024, 3, 1), ROWS)
    wm.Manifest(tmp_path).add(wm.ManifestRow(day="2024-03-02", status="missing_remote"))
    rows = q.load_month(tmp_path, "2024-03", ("BE",))
    assert set(rows["day"].dt.date) == {date(2024, 3, 1)}


def test_month_helpers() -> None:
    assert len(q.month_days("2024-02")) == 29 and len(q.month_days("2023-12")) == 31
    assert q.months_between("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]
