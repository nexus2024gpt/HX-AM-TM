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


class Resp:
    def __init__(self, status, payload=None, retry_after=None):
        self.status_code, self._payload = status, payload or {}
        self.headers = {"retry-after": retry_after} if retry_after else {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class Client:
    def __init__(self, answers):
        self.answers = list(answers)

    def post(self, url, data):
        return self.answers.pop(0)


def test_throttling_is_waited_out(monkeypatch) -> None:
    monkeypatch.setattr(ti.time, "sleep", lambda s: None)
    ok = {"query": {"pages": [{"title": "Berlin", "pageprops": {"wikibase_item": "Q64"}}]}}
    client = Client(
        [Resp(429, retry_after="1"), Resp(200, {"error": {"code": "maxlag"}}), Resp(200, ok)]
    )
    assert ti.resolve_batch(client, "de.wikipedia", ["Berlin"]) == {"Berlin": "Q64"}


def test_endless_throttling_gives_up(monkeypatch) -> None:
    import pytest

    monkeypatch.setattr(ti.time, "sleep", lambda s: None)
    with pytest.raises(ti.Throttled):
        ti.resolve_batch(Client([Resp(429)] * 6), "de.wikipedia", ["Berlin"])
