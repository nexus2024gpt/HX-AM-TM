"""Название статьи → QID: нормализация, перенаправление, страница без QID.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не ответ API Википедии: JSON собран вручную по формату formatversion=2.
"""

from __future__ import annotations

from identity import titles as ti


def test_normalized_redirected_and_missing_titles() -> None:
    payload = {"query": {
        "normalized": [{"from": "Olaf_Scholz", "to": "Olaf Scholz"}, {"from": "Spezial:Suche", "to": "Spezial:Suche"}],
        "redirects": [{"from": "Kanzler Scholz", "to": "Olaf Scholz"}],
        "pages": [{"title": "Olaf Scholz", "pageprops": {"wikibase_item": "Q61053"}},
                  {"title": "Gelöschte Seite", "missing": True}, {"title": "Spezial:Suche", "special": True}],
    }}  # fmt: skip
    got = ti.resolve_payload(
        ["Olaf_Scholz", "Kanzler Scholz", "Gelöschte Seite", "Spezial:Suche"], payload
    )
    assert got == {
        "Olaf_Scholz": "Q61053",
        "Kanzler Scholz": "Q61053",
        "Gelöschte Seite": None,
        "Spezial:Suche": None,
    }


def test_batches_of_fifty() -> None:
    assert [len(b) for b in ti.batches([str(i) for i in range(120)])] == [50, 50, 20]
