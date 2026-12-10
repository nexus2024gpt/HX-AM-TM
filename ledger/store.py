"""Живой журнал прогнозов в Postgres: запись только добавляется (TM-1; PIPELINE, шаг 8).

    python -m ledger.store --migrate     # создать таблицы журнала в базе DATABASE_URL (повторно безопасно)

Таблицы (`ledger/sql/001_journal.sql`; журнал проверок — `002_checks.sql`, модуль `ledger.checks`): `forecasts` (прогноз, все базовые уровни, `source_max_day` — последний
день в индексе источника в момент записи, `ex_ante` — прогноз записан до публикации дня t0 + 1), `outcomes`
(исход прогноза, ровно один; `b_present` — страна B присутствовала всё окно цели), `processed_days` (день обработан, даже если прогнозов ноль). UPDATE, DELETE и
TRUNCATE запрещает триггер. Ограничение: роль-владелец таблиц может снять триггер — защита от ошибки кода,
а не от владельца базы.

@invariant: модуль только вставляет; функций изменения и удаления записей нет
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import pandas as pd
import psycopg
from psycopg import sql

from collect.config import read_env

#: Миграции по номеру: 001 — прогнозы и функция запрета изменений, 002 — журнал проверок.
MIGRATIONS = sorted((Path(__file__).resolve().parent / "sql").glob("[0-9][0-9][0-9]_*.sql"))
FORECAST_COLUMNS = [
    "protocol", "model_ref", "code_sha", "theta", "qid", "a", "b", "d", "t0", "horizon_last",
    "p_model", "p_model_raw", "p_base1", "p_base2", "p_base3", "p_base4", "p_base5", "p_base6", "source_max_day",
]  # fmt: skip


def connect(schema: str | None = None) -> psycopg.Connection:
    """Подключение по DATABASE_URL; `schema` — отдельная схема (тесты)."""
    dsn = read_env().get("DATABASE_URL", "")
    if not dsn:
        raise RuntimeError("DATABASE_URL не задан (scripts/db-setup.ps1)")
    conn = psycopg.connect(dsn, autocommit=False)
    if schema:
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
    return conn


def migrate(conn: psycopg.Connection) -> None:
    for path in MIGRATIONS:
        conn.execute(path.read_text(encoding="utf-8"))
    conn.commit()


def insert_forecasts(conn: psycopg.Connection, rows: pd.DataFrame) -> int:
    """Вставить прогнозы; повтор того же (theta, qid, d, b) — ошибка уникальности, а не перезапись."""
    statement = sql.SQL("COPY forecasts ({}) FROM STDIN").format(
        sql.SQL(", ").join(map(sql.Identifier, FORECAST_COLUMNS))
    )
    with conn.cursor() as cur, cur.copy(statement) as copy:
        for rec in rows[FORECAST_COLUMNS].itertuples(index=False):
            copy.write_row([_py(v) for v in rec])
    return len(rows)


def insert_outcomes(
    conn: psycopg.Connection, rows: Iterable[tuple[int, int, int | None, date]]
) -> int:
    """Исходы: (forecast_id, y, tau, data_max_day)."""
    rows = list(rows)
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO outcomes (forecast_id, y, tau, b_present, data_max_day) VALUES (%s, %s, %s, %s, %s)",
            rows,
        )
    return len(rows)


def mark_processed(
    conn: psycopg.Connection, theta: str, t0: date, n: int, source_max_day: date, code_sha: str
) -> None:
    conn.execute(
        "INSERT INTO processed_days (theta, t0, forecasts, source_max_day, code_sha) VALUES (%s, %s, %s, %s, %s)",
        (theta, t0, n, source_max_day, code_sha),
    )


def processed(conn: psycopg.Connection, theta: str) -> set[date]:
    return {r[0] for r in conn.execute("SELECT t0 FROM processed_days WHERE theta = %s", (theta,))}


def open_forecasts(conn: psycopg.Connection, theta: str, horizon_closed_by: date) -> pd.DataFrame:
    """Прогнозы без исхода, у которых окно цели и подтверждение закрыты к `horizon_closed_by`."""
    cur = conn.execute(
        "SELECT f.id, f.qid, f.b, f.d, f.t0 FROM forecasts f LEFT JOIN outcomes o ON o.forecast_id = f.id "
        "WHERE f.theta = %s AND o.forecast_id IS NULL AND f.horizon_last + 2 <= %s",
        (theta, horizon_closed_by),
    )
    return pd.DataFrame(cur.fetchall(), columns=["id", "qid", "b", "d", "t0"])


def _py(v):
    if isinstance(v, pd.Timestamp):
        return v.date()
    if hasattr(v, "item"):
        return v.item()
    return v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Живой журнал прогнозов (Postgres)")
    ap.add_argument("--migrate", action="store_true", required=True)
    ap.parse_args(argv)
    with connect() as conn:
        migrate(conn)
    sys.stdout.write("таблицы журнала на месте\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
