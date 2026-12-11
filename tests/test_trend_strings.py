"""Тождество строк Trending Now: только однозначное совпадение, точное название сильнее урезанного.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: словарь и строки собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from identity import trend_strings as ts

QMAP = pd.DataFrame(
    {
        "project": [
            "en.wikipedia",
            "en.wikipedia",
            "de.wikipedia",
            "en.wikipedia",
            "fr.wikipedia",
            "en.wikipedia",
        ],
        "article": [
            "Real_Madrid_CF",
            "Gladiator_(2000_film)",
            "Mercury",
            "Mercury",
            "Paris",
            "Paris",
        ],
        "qid": ["Q8682", "Q128518", "Q308", "Q925", "Q90", "Q90"],
    }
)


def test_dictionary_unique_only_and_strip_parentheses() -> None:
    lookup, ambiguous = ts.dictionary(QMAP)
    assert lookup["gladiator"] == "Q128518"  # без уточнения в скобках
    assert lookup["paris"] == "Q90"  # одно и то же в двух разделах — однозначно
    assert "mercury" not in lookup and "mercury" in ambiguous


def test_match_uses_only_the_trend_string() -> None:
    lookup, ambiguous = ts.dictionary(QMAP)
    trends = pd.DataFrame(
        {"trends": ["Paris", "real madrid vs barcelona", "mercury", "unknown thing"]}
    )
    out = ts.match(trends, lookup, ambiguous).set_index("trends")
    assert out.loc["Paris", "qid"] == "Q90" and out.loc["Paris", "rule"] == "trend"
    # соседний запрос «real madrid cf» не делает матч клубом
    assert pd.isna(out.loc["real madrid vs barcelona", "qid"])
    assert pd.isna(out.loc["mercury", "qid"]) and out.loc["mercury", "ambiguous"]
    assert pd.isna(out.loc["unknown thing", "qid"]) and not out.loc["unknown thing", "ambiguous"]


def test_service_pages_are_not_accepted() -> None:
    table = pd.DataFrame({"trends": ["mercury", "drake"], "qid": ["Q1", "Q2"], "rule": ["trend", "trend"],
                          "ambiguous": [False, False]})  # fmt: skip
    p31 = pd.DataFrame({"qid": ["Q1", "Q2"], "value": ["Q4167410", "Q5"]})
    out = ts.drop_service(table, p31)
    assert out["rule"].tolist() == ["service", "trend"]
    assert out["qid"].isna().tolist() == [True, False]
