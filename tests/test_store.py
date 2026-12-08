"""Живой журнал в Postgres: запись только добавляется (TM-1), признак «до исхода» считается базой.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не прогнозы: строки собраны вручную. Тесты идут в отдельной временной схеме
базы DATABASE_URL и пропускаются, если базы нет (CI).
"""

from __future__ import annotations

import uuid
from datetime import date

import pandas as pd
import psycopg
import pytest

from collect.config import read_env
from ledger import store

pytestmark = pytest.mark.skipif(not read_env().get("DATABASE_URL"), reason="нет DATABASE_URL")


@pytest.fixture
def conn():
    schema = f"test_{uuid.uuid4().hex[:10]}"
    c = store.connect(schema)
    store.migrate(c)
    yield c
    c.rollback()
    c.execute(psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(psycopg.sql.Identifier(schema)))
    c.commit()
    c.close()


def forecast(qid="Q1", t0=date(2026, 12, 7), source_max_day=date(2026, 12, 7)) -> pd.DataFrame:
    row = {"protocol": "0002r2", "model_ref": "p0002r2-6bd9508-theta90", "code_sha": "abc1234", "theta": "90",
           "qid": qid, "a": "US", "b": "DE", "d": date(2026, 12, 5), "t0": t0, "horizon_last": date(2026, 12, 21),
           "p_model": 0.01, "p_model_raw": 0.011, "source_max_day": source_max_day}  # fmt: skip
    row |= {f"p_base{i}": 0.005 for i in range(1, 7)}
    return pd.DataFrame([row])


def test_insert_and_ex_ante_is_computed_by_the_database(conn) -> None:
    store.insert_forecasts(conn, forecast("Q1", source_max_day=date(2026, 12, 7)))
    store.insert_forecasts(conn, forecast("Q2", source_max_day=date(2026, 12, 8)))
    conn.commit()
    got = dict(conn.execute("SELECT qid, ex_ante FROM forecasts").fetchall())
    assert got == {"Q1": True, "Q2": False}  # день t0 + 1 уже был в источнике — прогноз поздний


@pytest.mark.parametrize("statement", [
    "UPDATE forecasts SET p_model = 0.5",
    "DELETE FROM forecasts",
    "TRUNCATE forecasts CASCADE",
])  # fmt: skip
def test_forecasts_cannot_be_changed(conn, statement) -> None:
    store.insert_forecasts(conn, forecast())
    conn.commit()
    with pytest.raises(psycopg.errors.RaiseException):
        conn.execute(statement)
    conn.rollback()
    assert conn.execute("SELECT p_model FROM forecasts").fetchone()[0] == 0.01


def test_same_forecast_twice_is_refused_not_overwritten(conn) -> None:
    store.insert_forecasts(conn, forecast())
    conn.commit()
    with pytest.raises(psycopg.errors.UniqueViolation):
        store.insert_forecasts(conn, forecast())
    conn.rollback()


def test_outcome_once_and_unchangeable(conn) -> None:
    store.insert_forecasts(conn, forecast())
    fid = conn.execute("SELECT id FROM forecasts").fetchone()[0]
    store.insert_outcomes(conn, [(fid, 1, 4, True, date(2026, 12, 23))])
    conn.commit()
    with pytest.raises(psycopg.errors.UniqueViolation):
        store.insert_outcomes(conn, [(fid, 0, None, True, date(2026, 12, 24))])
    conn.rollback()
    with pytest.raises(psycopg.errors.RaiseException):
        conn.execute("UPDATE outcomes SET y = 0")
    conn.rollback()


def test_open_forecasts_wait_for_window_and_confirmation(conn) -> None:
    store.insert_forecasts(conn, forecast())  # окно до 21.12, подтверждение до 23.12
    conn.commit()
    assert store.open_forecasts(conn, "90", date(2026, 12, 22)).empty
    assert len(store.open_forecasts(conn, "90", date(2026, 12, 23))) == 1
    fid = int(store.open_forecasts(conn, "90", date(2026, 12, 23))["id"].iloc[0])
    store.insert_outcomes(conn, [(fid, 0, None, True, date(2026, 12, 23))])
    conn.commit()
    assert store.open_forecasts(conn, "90", date(2026, 12, 30)).empty


def test_processed_days_are_append_only(conn) -> None:
    store.mark_processed(conn, "90", date(2026, 12, 7), 0, date(2026, 12, 7), "abc1234")
    conn.commit()
    assert store.processed(conn, "90") == {date(2026, 12, 7)}
    with pytest.raises(psycopg.errors.RaiseException):
        conn.execute("DELETE FROM processed_days")
    conn.rollback()
