"""Загрузчик Wikimedia: разбор файла дня, индекс, манифест, повторы и идемпотентность — без сети.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: строки собраны вручную в формате файла.
"""

from __future__ import annotations

from datetime import date

import httpx
import pandas as pd
import pytest

from collect import wikimedia as wm
from collect.config import read_env

# country \t cc \t project \t page_id \t title \t qid \t views ; пустой QID — две кавычки
TSV = (
    b"Netherlands\tNL\ten.wikipedia\t1\tAlpha\tQ1\t150\n"
    b"Belgium\tBE\tnl.wikipedia\t2\tBeta\tQ2\t200\n"
    b'Belgium\tBE\twikitech.wikimedia\t3\tPortal:X\t""\t120\n'
    b"Poland\tPL\tpl.wikipedia\t4\tDelta\tQ4\t95\n"
)

INDEX = (
    '<a href="2023-02-06.tsv">x</a> <a href="2023-02-08.tsv">y</a> <a href="00_README.html">r</a>'
)


def test_parse_tsv_keeps_qid_rows_and_counts_losses() -> None:
    df, total, no_qid = wm.parse_tsv(TSV)
    assert (total, no_qid, len(df)) == (4, 1, 3)
    assert list(df.columns) == wm.KEEP
    assert df["qid"].tolist() == ["Q1", "Q2", "Q4"]
    assert str(df["views"].dtype) == "int32"
    assert str(df["page_id"].dtype) == "int64"


def test_parse_index_ignores_non_data_links() -> None:
    assert wm.parse_index(INDEX) == {date(2023, 2, 6), date(2023, 2, 8)}


def test_paths_are_partitioned_by_day(tmp_path) -> None:
    p = wm.snapshot_path(tmp_path, date(2023, 2, 6))
    assert p.name == "date=2023-02-06.parquet"
    assert p.parent == wm.snapshot_dir(tmp_path)


def client_returning(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ingest_day_writes_parquet_and_manifest_row(tmp_path) -> None:
    client = client_returning(lambda req: httpx.Response(200, content=TSV))
    row = wm.ingest_day(client, tmp_path, date(2023, 2, 6), in_index=True)
    assert row.status == "ok"
    assert (row.rows_total, row.rows_no_qid, row.rows_kept, row.countries) == (4, 1, 3, 3)
    assert len(row.sha256) == 64
    saved = pd.read_parquet(wm.snapshot_path(tmp_path, date(2023, 2, 6)))
    assert len(saved) == 3
    assert not list(wm.snapshot_dir(tmp_path).glob("*.tmp"))


def test_day_missing_in_index_is_a_state_not_zero(tmp_path) -> None:
    client = client_returning(lambda req: pytest.fail("в сеть ходить не должны"))
    row = wm.ingest_day(client, tmp_path, date(2023, 6, 19), in_index=False)
    assert row.status == "missing_remote"
    assert row.rows_total == 0 and row.sha256 == ""
    assert not wm.snapshot_path(tmp_path, date(2023, 6, 19)).exists()


def test_empty_file_is_a_state_not_an_empty_day(tmp_path) -> None:
    client = client_returning(lambda req: httpx.Response(200, content=b""))
    row = wm.ingest_day(client, tmp_path, date(2026, 11, 8), in_index=True)
    assert row.status == "empty_remote" and row.rows_total == 0
    assert not wm.snapshot_path(tmp_path, date(2026, 11, 8)).exists()


def test_404_is_missing_remote_not_error(tmp_path) -> None:
    client = client_returning(lambda req: httpx.Response(404))
    assert (
        wm.ingest_day(client, tmp_path, date(2023, 2, 6), in_index=True).status == "missing_remote"
    )


def test_fetch_retries_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(wm, "PAUSE_S", 0.0)
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, content=b"ok")

    assert wm.fetch_bytes(client_returning(handler), "https://example.invalid/x") == b"ok"
    assert calls["n"] == 3


def test_fetch_gives_up_after_retries(monkeypatch) -> None:
    monkeypatch.setattr(wm, "PAUSE_S", 0.0)
    client = client_returning(lambda req: httpx.Response(500))
    with pytest.raises(RuntimeError):
        wm.fetch_bytes(client, "https://example.invalid/x")


def test_manifest_last_record_wins_and_survives_reload(tmp_path) -> None:
    m = wm.Manifest(tmp_path)
    m.add(wm.ManifestRow(day="2023-02-06", status="error", detail="сбой"))
    m.add(wm.ManifestRow(day="2023-02-06", status="ok", rows_kept=3))
    rows = wm.read_manifest(tmp_path)
    assert rows["2023-02-06"].status == "ok" and rows["2023-02-06"].rows_kept == 3


def test_read_env_ignores_comments_and_process_env_wins(tmp_path, monkeypatch) -> None:
    f = tmp_path / "e"
    f.write_text("# комментарий\nA=1\nB=два\n", encoding="utf-8")
    monkeypatch.setenv("B", "из_окружения")
    assert read_env(f) == {"A": "1", "B": "из_окружения"}
