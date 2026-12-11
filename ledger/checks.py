"""Журнал проверок и поправка на множественные сравнения (ADR-0007 П5; TM-11).

    python -m ledger.checks --families   # сколько проверок в журнале по уровням и семействам
    python -m ledger.checks --list       # все записи

Каждый статистический тест — запись в таблице `checks` (`ledger/sql/002_checks.sql`), включая
отрицательные и разведочные: число гипотез для поправки считается по журналу, а не по памяти. Запись
только добавляется (триггер базы, как у журнала прогнозов).

Поправки, записанные до расчёта (ADR-0007 П5):
  - **уровень 1** — две цепочки, графическая процедура (Bretz et al. 2009): каждой цепочке α/2; внутри —
    фиксированная последовательность (следующая гипотеза проверяется, только если подтвердилась
    предыдущая); α цепочки, подтверждённой целиком, переходит другой, и та продолжается с полным α.
    Ошибка первого рода по уровню ≤ α;
  - **уровень 2** — Бенджамини–Хохберг по всем записям уровня 2 журнала.

@invariant: модуль только вставляет и читает; функций изменения и удаления записей нет
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import psycopg

LEVELS = ("1", "2", "3", "gate")
OUTCOMES = ("supported", "rejected", "not_robust", "inconclusive", "described")


@dataclass(frozen=True)
class Check:
    protocol: str
    hypothesis: str
    level: str
    family: str
    dataset: str
    measure: str
    outcome: str
    code_sha: str
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    note: str = ""


COLUMNS = tuple(Check.__dataclass_fields__)


def record(conn: psycopg.Connection, check: Check) -> int:
    """Записать проверку; вернуть её номер. Исправление — новая запись, а не правка."""
    if check.level not in LEVELS or check.outcome not in OUTCOMES:
        raise ValueError(f"уровень {check.level!r} или исход {check.outcome!r} вне перечня")
    values = asdict(check)
    placeholders = ", ".join(["%s"] * len(COLUMNS))
    row = conn.execute(
        f"INSERT INTO checks ({', '.join(COLUMNS)}) VALUES ({placeholders}) RETURNING id",
        [values[c] for c in COLUMNS],
    ).fetchone()
    assert row is not None
    return int(row[0])


def family_counts(conn: psycopg.Connection) -> dict[tuple[str, str], int]:
    """Число проверок по (уровень, семейство) — знаменатель поправки."""
    cur = conn.execute("SELECT level, family, count(*) FROM checks GROUP BY level, family")
    return {(level, family): int(n) for level, family, n in cur.fetchall()}


def level2_pvalues(conn: psycopg.Connection) -> list[tuple[int, float]]:
    """Все p-значения уровня 2 журнала — вход Бенджамини–Хохберга."""
    cur = conn.execute(
        "SELECT id, p_value FROM checks WHERE level = '2' AND p_value IS NOT NULL ORDER BY id"
    )
    return [(int(i), float(p)) for i, p in cur.fetchall()]


# ---------------------------------------------------------------- поправки


def fixed_sequence(pvalues: Sequence[float], alpha: float) -> int:
    """Сколько гипотез цепочки подтверждено подряд с начала: первая неудача останавливает."""
    n = 0
    for p in pvalues:
        if p > alpha:
            break
        n += 1
    return n


def two_chains(
    chain_r: Sequence[float], chain_m: Sequence[float], alpha: float = 0.05
) -> tuple[int, int]:
    """Уровень 1: (подтверждено в цепочке Р, подтверждено в цепочке М) по графической процедуре."""
    n_r = fixed_sequence(chain_r, alpha / 2)
    n_m = fixed_sequence(chain_m, alpha / 2)
    if n_r == len(chain_r) and n_m < len(chain_m):
        n_m = fixed_sequence(chain_m, alpha)
    elif n_m == len(chain_m) and n_r < len(chain_r):
        n_r = fixed_sequence(chain_r, alpha)
    return n_r, n_m


def benjamini_hochberg(pvalues: Sequence[float], q: float = 0.05) -> list[bool]:
    """Уровень 2: какие гипотезы отвергнуты при доле ложных открытий q (пошагово вверх)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    k = 0
    for rank, i in enumerate(order, 1):
        if pvalues[i] <= q * rank / m:
            k = rank
    rejected = [False] * m
    for i in order[:k]:
        rejected[i] = True
    return rejected


def main(argv: list[str] | None = None) -> int:
    from ledger.store import connect

    ap = argparse.ArgumentParser(description="Журнал проверок")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--families", action="store_true")
    group.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    with connect() as conn:
        if args.families:
            counts = family_counts(conn)
            for (level, family), n in sorted(counts.items()):
                sys.stdout.write(f"уровень {level}, семейство {family}: {n}\n")
            sys.stdout.write(f"всего проверок: {sum(counts.values())}\n")
        else:
            cur = conn.execute(
                "SELECT id, recorded_at::date, protocol, hypothesis, level, family, outcome, "
                "estimate, p_value FROM checks ORDER BY id"
            )
            for row in cur.fetchall():
                sys.stdout.write(" | ".join("" if v is None else str(v) for v in row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
