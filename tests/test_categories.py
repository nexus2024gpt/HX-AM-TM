"""Разметка категорий: приоритет опорных классов, смерть к старту, место, вид спорта, служебные страницы.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: свойства и предки классов собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from trends import categories as tc


def _claims(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["qid", "prop", "value"])


ANCHORS = pd.DataFrame(
    [
        ("Qgame", "Q7889"),  # класс «мобильная игра» → видеоигра и программа
        ("Qgame", "Q7397"),
        ("Qcity", "Q486972"),
        ("Q5", "Q5"),
        ("Qlist", "Q13406463"),
        ("Qteam", "Q43229"),  # организация без признака спорта
        ("Qodd", None),
    ],
    columns=["cls", "anchor"],
)

EPISODES = pd.DataFrame(
    {
        "qid": ["Q1", "Q2", "Q3", "Q4", "Q5x", "Q6", "Q7"],
        "episode_start": pd.to_datetime(["2024-03-10"] * 7),
    }
)

CLAIMS = _claims(
    [
        ("Q1", "P31", "Qgame"),
        ("Q2", "P31", "Qcity"),
        ("Q3", "P31", "Q5"),
        ("Q3", "P570", "2024-03-08T00:00:00Z"),  # умер за 2 дня до старта
        ("Q4", "P31", "Q5"),
        ("Q4", "P570", "2020-01-01T00:00:00Z"),  # давно — не «смерть»
        ("Q5x", "P31", "Qlist"),
        ("Q6", "P31", "Qteam"),
        ("Q6", "P641", "Q2736"),  # вид спорта — спорт
        ("Q7", "P31", "Qodd"),  # класс без опорных — не размечен
    ]
)


def test_rules() -> None:
    out = tc.label(EPISODES, CLAIMS, ANCHORS).set_index("qid")
    assert out.loc["Q1", "category"] == tc.GAMES  # частное раньше общего
    assert out.loc["Q2", "category"] == tc.NEWS and out.loc["Q2", "rule"] == "place"
    assert out.loc["Q3", "category"] == tc.DEATHS and out.loc["Q3", "rule"] == "P570"
    assert out.loc["Q4", "category"] == tc.PERSONS
    assert out.loc["Q5x", "category"] == tc.SERVICE
    assert out.loc["Q6", "category"] == tc.SPORT and out.loc["Q6", "rule"] == "P641"
    assert pd.isna(out.loc["Q7", "category"]) and out.loc["Q7", "rule"] == "none"


def test_coverage_excludes_service_pages() -> None:
    share, dist = tc.coverage(tc.label(EPISODES, CLAIMS, ANCHORS))
    assert share == 5 / 6  # из 6 несслужебных не размечен один
    assert tc.SERVICE not in dist.index


def test_death_after_start_is_not_known_at_t0() -> None:
    claims = _claims([("Q3", "P31", "Q5"), ("Q3", "P570", "2024-03-12T00:00:00Z")])
    out = tc.label(EPISODES[EPISODES["qid"] == "Q3"], claims, ANCHORS)
    assert out.loc[0, "category"] == tc.PERSONS


def test_anchor_list_is_consistent() -> None:
    qids = [a for a, *_ in tc.ANCHORS]
    assert len(qids) == len(set(qids))
    used = {cat for _a, _l, cat, _e in tc.ANCHORS} - {tc.SERVICE, tc.PLACE}
    assert used <= set(tc.CATEGORIES)
    assert set(tc.CATEGORIES) - used == {tc.DEATHS}  # «смерть» — правило, а не класс


def test_failed_batch_splits_and_unanswered_class_is_not_empty(monkeypatch) -> None:
    """Пакет без целого ответа делится пополам; класс, на который служба не ответила, — не «без опорных»."""
    monkeypatch.setattr(tc.wd, "GAP_S", 0)

    def ask(_client, part: list[str]):
        if "Qbad" in part:
            return None  # оборванный ответ на любой пакет с Qbad
        return [(c, "Q5") for c in part if c == "Qh"]

    monkeypatch.setattr(tc, "_ask_anchors", ask)
    frames, failed = tc._anchors_split(None, ["Qh", "Qx", "Qbad", "Qy"])
    table = pd.concat(frames, ignore_index=True)
    assert failed == ["Qbad"]
    assert "Qbad" not in set(table["cls"])
    assert set(table.loc[table["anchor"].isna(), "cls"]) == {"Qx", "Qy"}
    assert table.loc[table["cls"] == "Qh", "anchor"].tolist() == ["Q5"]


def test_broken_connection_is_retried_not_raised(monkeypatch) -> None:
    """Обрыв соединения посреди тела — повтор; после всех попыток — None (пакет делится), а не исключение."""
    import httpx

    monkeypatch.setattr(tc.time, "sleep", lambda _s: None)

    class Client:
        calls = 0

        def post(self, *_a, **_k):
            Client.calls += 1
            raise httpx.RemoteProtocolError("incomplete chunked read")

    assert tc._ask_anchors(Client(), ["Q1"]) is None
    assert Client.calls == tc.wd.RETRIES


def test_anchors_from_graph_closure_with_cycle() -> None:
    """Предки по прямым родителям: сам класс, цепочка, цикл P279 не зацикливает; без опорных — пусто."""
    graph = pd.DataFrame(
        [
            ("Qmob", "Qgame"),
            ("Qgame", "Q7889"),
            ("Q7889", "Qsoft"),
            ("Qsoft", "Qgame"),
            ("Qlone", None),
        ],
        columns=["cls", "parent"],
    )
    out = tc.anchors_from_graph(graph, ["Qmob", "Q5", "Qlone"])
    got = {c: set(g["anchor"].dropna()) for c, g in out.groupby("cls")}
    assert got["Qmob"] == {"Q7889"}
    assert got["Q5"] == {"Q5"}  # сам класс — опорный
    assert got["Qlone"] == set()


def test_resolve_redirects_caches_and_maps(monkeypatch, tmp_path) -> None:
    """Перенаправление → цель; не-перенаправление кэшируется пустой целью и повторно не спрашивается."""
    import httpx

    monkeypatch.setattr(tc.wd, "wikidata_dir", lambda _d: tmp_path)
    monkeypatch.setattr(tc.time, "sleep", lambda _s: None)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["ids"].split("|")
        calls.append(ids)
        ent = {
            q: ({"redirects": {"from": q, "to": "Q999"}} if q == "Q1" else {"id": q}) for q in ids
        }
        return httpx.Response(200, json={"entities": ent})

    monkeypatch.setattr(
        tc.wm, "make_client", lambda _ua: httpx.Client(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(
        tc.Settings, "load", classmethod(lambda cls: type("S", (), {"user_agent": "t"})())
    )
    assert tc.resolve_redirects(tmp_path, ["Q1", "Q2"]) == {"Q1": "Q999"}
    assert tc.resolve_redirects(tmp_path, ["Q1", "Q2"]) == {"Q1": "Q999"}
    assert calls == [["Q1", "Q2"]]  # второй раз — из кэша
