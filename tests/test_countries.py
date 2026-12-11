"""Реестр стран: классы видимости по годам и карточка, в которой «нет данных» названо, а не пропущено.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: таблица присутствия собрана вручную.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from countries import card, visibility


def _presence(code: str, first: str, last: str, present_every: int) -> pd.DataFrame:
    days = pd.date_range(first, last, freq="D")
    present = [i % present_every == 0 for i in range(len(days))]
    return pd.DataFrame({"day": days, "country_code": code, "present": present})


@pytest.mark.parametrize(
    ("share", "expected"),
    [(1.0, "full"), (0.95, "full"), (0.949, "partial"), (0.5, "partial"), (0.49, "invisible")],
)
def test_classify_bounds(share: float, expected: str) -> None:
    assert visibility.classify(share) == expected


def test_build_by_year_and_overall() -> None:
    presence = pd.concat(
        [
            _presence("DE", "2023-02-06", "2025-12-31", 1),  # всегда
            _presence("XX", "2023-02-06", "2025-12-31", 2),  # через день
            _presence("DE", "2026-01-01", "2026-02-01", 1),  # после окна — не считается
        ]
    )
    table = visibility.build(presence)
    de = table[table["country_code"] == "DE"].set_index("year")
    assert de.loc["all", "visibility"] == "full"
    assert de.loc["all", "days"] == (date(2025, 12, 31) - date(2023, 2, 6)).days + 1
    assert set(de.index) == {"2023", "2024", "2025", "all"}
    xx = table[(table["country_code"] == "XX") & (table["year"] == "all")].iloc[0]
    assert xx["visibility"] == "partial"


def test_country_card_names_missing_layers() -> None:
    table = visibility.build(_presence("DE", "2023-02-06", "2025-12-31", 1))
    text = card.render_country("DE", table, date(2025, 1, 8), {"DE", "FR"})
    assert "видимость в A: full" in text
    assert "источник B: собран" in text
    assert text.count(card.NO_SOURCE) == len(card.LAYERS)


def test_absent_country_is_not_zero() -> None:
    table = visibility.build(_presence("DE", "2023-02-06", "2025-12-31", 1))
    text = card.render_country("RU", table, date(2025, 1, 8), {"DE"})
    assert "absent" in text and "источник B: не собран" in text


def test_language_node_card_forbids_country_claims() -> None:
    text = card.render_language_node("tr", date(2025, 1, 8), {"de.wikipedia"})
    assert "вывод о мембране" in text and "не делается" in text
    assert "tr.wikipedia: не собран" in text
