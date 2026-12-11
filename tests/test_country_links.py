"""Страны в Wikidata: разбор ответа WDQS, однозначность ISO → QID, соседи.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: ответ WDQS собран вручную.
"""

from __future__ import annotations

import pytest

from countries import links as cl


def _b(iso: str, qid: str, niso: str | None = None, state: bool = True) -> dict:
    row = {
        "iso": {"value": iso},
        "c": {"value": f"http://www.wikidata.org/entity/{qid}"},
        "state": {"value": "true" if state else "false"},
    }
    if niso:
        row["niso"] = {"value": niso}
    return row


def test_parse_neighbors_and_island() -> None:
    payload = {
        "results": {"bindings": [_b("FR", "Q142", "DE"), _b("FR", "Q142", "ES"), _b("NZ", "Q664")]}
    }
    links = cl.parse(payload)
    assert cl.country_qids(links) == {"FR": "Q142", "NZ": "Q664"}
    assert cl.neighbors(links) == {"FR": {"DE", "ES"}, "NZ": set(), "DE": {"FR"}, "ES": {"FR"}}


def test_ambiguous_iso_refused() -> None:
    payload = {"results": {"bindings": [_b("XX", "Q1"), _b("XX", "Q2")]}}
    with pytest.raises(ValueError):
        cl.country_qids(cl.parse(payload))


def test_state_preferred_over_island() -> None:
    payload = {"results": {"bindings": [_b("CY", "Q229"), _b("CY", "Q644636", state=False)]}}
    assert cl.country_qids(cl.parse(payload)) == {"CY": "Q229"}


def test_border_symmetrized() -> None:
    payload = {"results": {"bindings": [_b("DE", "Q183", "NL"), _b("NL", "Q29999")]}}
    assert cl.neighbors(cl.parse(payload)) == {"DE": {"NL"}, "NL": {"DE"}}
