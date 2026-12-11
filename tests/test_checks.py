"""Журнал проверок: поправки уровня 1 и 2 и запись только добавлением.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: p-значения и записи собраны вручную. Тесты базы идут во временной схеме
DATABASE_URL и пропускаются без неё (CI).
"""

from __future__ import annotations

import uuid

import psycopg
import pytest

from collect.config import read_env
from ledger import checks as ck
from ledger import store


def test_fixed_sequence_stops_at_first_failure() -> None:
    assert ck.fixed_sequence([0.01, 0.02, 0.2, 0.001], 0.025) == 2
    assert ck.fixed_sequence([], 0.025) == 0


def test_two_chains_split_alpha() -> None:
    # 0.03 > α/2: без передачи ни одна цепочка не подтверждается
    assert ck.two_chains([0.03], [0.03, 0.01, 0.01]) == (0, 0)


def test_full_chain_passes_alpha_to_the_other() -> None:
    # Р подтверждена на α/2 целиком → М продолжает с полным α
    assert ck.two_chains([0.01], [0.04, 0.03, 0.2]) == (1, 2)
    # М подтверждена целиком → Р проверяется на полном α
    assert ck.two_chains([0.04], [0.01, 0.02, 0.001]) == (1, 3)


def test_failed_chain_does_not_close_the_other() -> None:
    assert ck.two_chains([0.5], [0.01, 0.02, 0.6]) == (0, 2)


def test_benjamini_hochberg_known_case() -> None:
    # m = 5, q = 0.05: пороги 0.01, 0.02, 0.03, 0.04, 0.05; наибольший ранг с p ≤ порога — 3
    p = [0.045, 0.001, 0.03, 0.2, 0.012]
    assert ck.benjamini_hochberg(p) == [False, True, True, False, True]


def test_benjamini_hochberg_none_rejected() -> None:
    assert ck.benjamini_hochberg([0.5, 0.9]) == [False, False]


def test_unknown_level_refused_before_database() -> None:
    bad = ck.Check("x", "K13", "4", "R", "B 2021", "gain", "supported", "abc")
    with pytest.raises(ValueError):
        ck.record(None, bad)  # type: ignore[arg-type]


needs_db = pytest.mark.skipif(not read_env().get("DATABASE_URL"), reason="нет DATABASE_URL")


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


def _check(h: str, level: str = "2", p: float | None = 0.01) -> ck.Check:
    return ck.Check(
        "0005r1", h, level, "secondary", "B 2021-2022", "gain", "supported", "abc", p_value=p
    )


@needs_db
def test_record_and_count(conn) -> None:
    ck.record(conn, _check("K9"))
    ck.record(conn, _check("K12", p=0.2))
    ck.record(conn, _check("KM1", level="gate", p=None))
    conn.commit()
    assert ck.family_counts(conn) == {("2", "secondary"): 2, ("gate", "secondary"): 1}
    assert [p for _, p in ck.level2_pvalues(conn)] == [0.01, 0.2]


@needs_db
@pytest.mark.parametrize(
    "statement", ["UPDATE checks SET outcome = 'rejected'", "DELETE FROM checks"]
)
def test_checks_are_append_only(conn, statement: str) -> None:
    ck.record(conn, _check("K9"))
    conn.commit()
    with pytest.raises(psycopg.errors.RaiseException):
        conn.execute(statement)
