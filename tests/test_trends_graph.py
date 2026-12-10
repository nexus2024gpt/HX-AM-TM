"""Реестр трендов и граф стран на синтетических событиях: момент знания, переходы внутри эпизода, рёбра.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: события собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from graph import build as gb
from graph import card as gc
from trends import card as tc
from trends import registry as tr

T = pd.Timestamp


def _ev(
    qid, country, day, *, start="2024-03-01", new=False, confirmed=True, common=False, views=500
):
    return {
        "qid": qid,
        "country_code": country,
        "day": T(day),
        "views": views,
        "confirmed_day": T(day) + pd.Timedelta(days=1) if confirmed else pd.NaT,
        "common_s1": common,
        "new_phenomenon": new,
        "episode_start": T(start) if start else pd.NaT,
        "silence_missing_max": 3,
    }


EVENTS = pd.DataFrame(
    [
        _ev("Q1", "DE", "2024-03-01", new=True, views=900),
        _ev("Q1", "FR", "2024-03-04"),
        _ev("Q1", "PL", "2024-03-10"),
        _ev("Q1", "GB", "2024-03-30"),  # позже 14 дней — не за 14 дней
        _ev("Q1", "UA", "2024-03-05", confirmed=False),  # не подтверждено — не переход
        _ev("Q2", "DE", "2024-05-01", start="2024-05-01", new=True, common=True),
        _ev("Q2", "FR", "2024-05-01", start="2024-05-01", new=True, common=True),
        _ev("Q2", "PL", "2024-05-03", start="2024-05-01"),
        _ev("Q3", "DE", "2024-06-01", start=None),  # вне эпизода
        _ev("Q3", "FR", "2024-06-03", start=None),
    ]
)


def test_registry_separates_known_and_outcome() -> None:
    table = tr.build(EVENTS).set_index("qid")
    q1 = table.loc["Q1"]
    assert q1["t0_countries"] == "DE" and not q1["t0_common_start"]
    assert q1["t0"] == T("2024-03-02") and q1["t0_views_max"] == 900
    assert q1["out_countries_14"] == "FR,PL" and q1["out_first_lag"] == 3
    assert q1["out_n_countries_all"] == 4  # DE, FR, PL, GB (UA не подтверждено)
    q2 = table.loc["Q2"]
    assert q2["t0_countries"] == "DE,FR" and q2["t0_common_start"]
    assert q2["out_countries_14"] == "PL"
    assert "Q3" not in table.index  # вне эпизода — не в реестре


def test_transitions_only_inside_episode_confirmed_not_common() -> None:
    trans = gb.transitions(EVENTS)
    pairs = set(zip(trans["qid"], trans["a"], trans["b"], strict=True))
    assert (
        ("Q1", "DE", "FR") in pairs and ("Q1", "FR", "PL") in pairs and ("Q1", "DE", "PL") in pairs
    )
    assert not any(q == "Q1" and "GB" in (a, b) for q, a, b in pairs)  # лаг > 14
    assert not any(q == "Q1" and "UA" in (a, b) for q, a, b in pairs)  # не подтверждено
    assert not any(q == "Q2" for q, _, _ in pairs)  # общий старт не переход; PL без источника
    assert not any(q == "Q3" for q, _, _ in pairs)  # вне эпизода


def test_edges_share_and_graph() -> None:
    trans = gb.transitions(EVENTS)
    edges = gb.edges(trans, EVENTS).set_index(["a", "b"])
    assert edges.loc[("DE", "FR"), "n"] == 1
    # событий DE в эпизодах, подтверждённых и не общих — одно (Q1); доля 1
    assert edges.loc[("DE", "FR"), "share"] == 1.0
    g = gb.to_networkx(edges.reset_index(), {"DE": "full", "FR": "full", "PL": "full"})
    assert g.has_edge("DE", "FR") and g.nodes["DE"]["visibility"] == "full"
    text = gc.render_node(g, "DE", 1)
    assert "FR" in text and "не коридор" in text


def test_trend_card_lists_episode_and_lags() -> None:
    registry = tr.build(EVENTS)
    text = tc.render("Q1", 90, registry[registry["qid"] == "Q1"], EVENTS[EVENTS["qid"] == "Q1"])
    assert "старт DE" in text and "+3 дн." in text and "wikidata.org/wiki/Q1" in text
