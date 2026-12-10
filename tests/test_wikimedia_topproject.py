"""Загрузчик top по разделам: разбор ответа, отсутствие раздела, резерв не запрашивается.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не ответы Wikimedia: JSON собран вручную, сеть не используется.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from collect import wikimedia_topproject as wp


def payload(n: int = 3) -> bytes:
    arts = [{"article": f"A{i}", "views": 5000 - i, "rank": i + 1} for i in range(n)]
    return json.dumps({"items": [{"project": "de.wikipedia", "articles": arts}]}).encode()


def test_parse_keeps_exact_views() -> None:
    df = wp.parse(payload(), "de.wikipedia")
    assert list(df.columns) == ["project", "article", "views", "rank"] and df["views"].tolist() == [
        5000,
        4999,
        4998,
    ]


def test_missing_project_is_a_state(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        wp.wm, "fetch_bytes", lambda c, url: None if "/uk.wikipedia/" in url else payload(2)
    )
    row = wp.ingest_day(object(), tmp_path, date(2022, 6, 1))
    assert row.missing == ["uk.wikipedia"] and row.status == "missing_countries"
    assert "uk.wikipedia" not in set(
        pd.read_parquet(wp.snapshot_path(tmp_path, date(2022, 6, 1)))["project"]
    )


def test_reserve_days_are_never_requested(tmp_path) -> None:
    with pytest.raises(ValueError):
        wp.ingest_day(object(), tmp_path, date(2026, 3, 1))
