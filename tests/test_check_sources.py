"""Реестр источников: у каждого взятого критерия страны есть источник; документ собирается из списка."""

from __future__ import annotations

from scripts import check_sources as cs


def test_every_taken_criterion_has_a_source() -> None:
    assert cs.uncovered() == []


def test_sources_name_only_real_criteria() -> None:
    known = set(cs.taken_criteria())
    for s in cs.SOURCES:
        assert set(s.criteria) <= known, (s.key, set(s.criteria) - known)


def test_external_sources_have_address_and_keys_are_unique() -> None:
    internal = (cs.OURS, cs.DERIVED, cs.REFERENCE)
    for s in cs.SOURCES:
        assert s.url or s.access in internal or s.key == "services", s.key
    keys = [s.key for s in cs.SOURCES]
    assert len(keys) == len(set(keys))


def test_document_names_every_source() -> None:
    text = cs.render({}, "2026-12-10")
    assert all(s.name in text for s in cs.SOURCES)
    assert "без источника 0" in text
