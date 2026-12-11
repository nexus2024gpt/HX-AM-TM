"""Замер утечки Wikidata: ранги как у `wdt:`, время к виду WDQS, сравнение «на t0 — сегодня».

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: утверждения и выгрузка собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from trends import wikidata_asof as wa


def _st(value, rank: str = "normal") -> dict:
    dv = {"id": value} if value.startswith("Q") else {"time": value}
    return {"rank": rank, "mainsnak": {"snaktype": "value", "datavalue": {"value": dv}}}


def test_best_rank_like_wdt() -> None:
    assert wa.best_values([_st("Q1"), _st("Q2", "preferred")]) == {"Q2"}
    assert wa.best_values([_st("Q1"), _st("Q2", "deprecated")]) == {"Q1"}
    novalue = {"rank": "normal", "mainsnak": {"snaktype": "novalue"}}
    assert wa.best_values([novalue]) == set()


def test_time_normalized_to_wdqs() -> None:
    assert wa.norm_time("+1995-00-00T00:00:00Z") == "1995-01-01T00:00:00Z"
    assert wa.best_values([_st("+2006-07-12T00:00:00Z")]) == {"2006-07-12T00:00:00Z"}


def test_compare_and_summary() -> None:
    sample = pd.DataFrame({"qid": ["Q1", "Q2", "Q3"], "t0": pd.to_datetime(["2024-01-01"] * 3)})
    today = pd.DataFrame(
        [("Q1", "P17", "Q30"), ("Q1", "P27", "Q30"), ("Q2", "P17", "Q31")],
        columns=["qid", "prop", "value"],
    )
    past = {"Q1": {"P17": {"Q30"}}, "Q2": {"P17": {"Q31"}}, "Q3": None}
    table = wa.compare(sample, today, past)
    s = wa.summary(table)
    assert (
        s.loc["P27", "доля_утечки"] == 0.5
    )  # Q1 получил P27 после t0; Q3 на t0 не было — не в доле
    assert s.loc["P17", "доля_расхождения"] == 0.0
    assert not table.loc[table["qid"] == "Q3", "existed"].any()


def test_empty_claims_list_and_redirect() -> None:
    assert wa.parse_entity({"id": "Q1", "claims": []}) == {p: set() for p in wa.wd.PROPS}
    assert wa.parse_entity({"entity": "Q1", "redirect": "Q2"}) is None
