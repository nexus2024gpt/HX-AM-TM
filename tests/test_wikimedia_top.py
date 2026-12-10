"""Загрузчик top-per-country: разбор ответа API, статус дня при отсутствии страны.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не ответы Wikimedia: JSON собран вручную, сеть не используется.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

from collect import wikimedia_top as wt


def payload(n: int = 3) -> bytes:
    arts = [
        {"article": f"A{i}", "project": "de.wikipedia", "views_ceil": 1000 - i * 100, "rank": i + 1}
        for i in range(n)
    ]
    return json.dumps({"items": [{"country": "DE", "articles": arts}]}).encode()


def test_parse_keeps_rank_and_rounded_views() -> None:
    df = wt.parse(payload(), "DE")
    assert list(df.columns) == ["country_code", "article", "project", "views_ceil", "rank"]
    assert df["rank"].tolist() == [1, 2, 3] and df["views_ceil"].iloc[0] == 1000


class FakeClient:
    def __init__(self, missing: set[str]) -> None:
        self.missing = missing


def test_missing_country_is_a_state_not_zero(tmp_path, monkeypatch) -> None:
    def fetch(client, url):
        cc = url.split("top-per-country/")[1][:2]
        return None if cc in client.missing else payload(2)

    monkeypatch.setattr(wt.wm, "fetch_bytes", fetch)
    monkeypatch.setattr(wt.time, "sleep", lambda s: None)
    row = wt.ingest_day(FakeClient({"NL"}), tmp_path, date(2022, 6, 1))
    assert row.status == "missing_countries" and row.missing == ["NL"] and row.countries == 7
    saved = pd.read_parquet(wt.snapshot_path(tmp_path, date(2022, 6, 1)))
    assert "NL" not in set(saved["country_code"]) and len(saved) == 14


def test_false_404_is_retried(monkeypatch) -> None:
    answers = iter([None, None, payload(1)])
    monkeypatch.setattr(wt.wm, "fetch_bytes", lambda c, url: next(answers))
    monkeypatch.setattr(wt.time, "sleep", lambda s: None)
    assert wt.fetch_or_none(object(), "u") is not None


def test_persistent_404_is_a_gap(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(wt.wm, "fetch_bytes", lambda c, url: calls.append(1))
    monkeypatch.setattr(wt.time, "sleep", lambda s: None)
    assert wt.fetch_or_none(object(), "u") is None and len(calls) == wt.NOT_FOUND_RETRIES + 1


def test_extension_fetches_only_new_countries_and_keeps_old_rows(tmp_path, monkeypatch) -> None:
    day = date(2022, 6, 1)
    old = wt.parse(payload(3), "DE")
    wt.wm.write_parquet_atomic(old, wt.snapshot_path(tmp_path, day))
    asked = []

    def fetch(client, url):
        asked.append(url.split("top-per-country/")[1][:2])
        return payload(2)

    monkeypatch.setattr(wt.wm, "fetch_bytes", fetch)
    row = wt.ingest_day(object(), tmp_path, day, ("DE", "FR"))
    assert asked == ["FR"]  # DE уже есть — не запрашивается
    saved = pd.read_parquet(wt.snapshot_path(tmp_path, day))
    pd.testing.assert_frame_equal(saved[saved["country_code"] == "DE"].reset_index(drop=True), old)
    assert row.status == "ok" and row.countries == 2 and row.rows == 5


def test_todo_days_by_requested_keys(tmp_path) -> None:
    done, partial = date(2022, 6, 1), date(2022, 6, 2)
    wt.wm.write_parquet_atomic(
        pd.concat([wt.parse(payload(1), "DE"), wt.parse(payload(1), "FR")]),
        wt.snapshot_path(tmp_path, done),
    )
    wt.wm.write_parquet_atomic(wt.parse(payload(1), "DE"), wt.snapshot_path(tmp_path, partial))
    days = [done, partial, date(2022, 6, 3)]
    todo = wt.todo_days(days, lambda d: wt.snapshot_path(tmp_path, d), ("DE", "FR"), "country_code")
    assert todo == [partial, date(2022, 6, 3)]
