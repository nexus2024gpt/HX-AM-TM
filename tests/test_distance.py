"""Расстояние по столицам: гаверсинус на известной паре, выбор столицы по населению.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: ответ WDQS собран вручную.
"""

from __future__ import annotations

import pytest

from countries import distance as cd


def _b(iso: str, cap: str, lat: float, lon: float, pop: float | None = None) -> dict:
    row = {"iso": {"value": iso}, "cap": {"value": f"http://www.wikidata.org/entity/{cap}"},
           "coord": {"value": f"Point({lon} {lat})"}}  # fmt: skip
    if pop is not None:
        row["pop"] = {"value": str(pop)}
    return row


def test_capital_by_population_and_distance() -> None:
    payload = {"results": {"bindings": [
        _b("NL", "Q727", 52.37, 4.89, 900_000), _b("NL", "Q36600", 52.08, 4.30, 550_000),
        _b("DE", "Q64", 52.52, 13.405, 3_600_000),
    ]}}  # fmt: skip
    caps = cd.parse(payload)
    assert caps.set_index("iso").at["NL", "capital"] == "Q727"  # Амстердам, а не Гаага
    d = cd.distances(caps)
    assert d[("NL", "DE")] == pytest.approx(577, abs=10)  # Амстердам — Берлин ≈ 577 км
    assert d[("NL", "DE")] == d[("DE", "NL")]
