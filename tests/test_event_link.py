"""I3: дата явления в ±14 днях от t0 и связь с целью — через P17 явления или страну места P276.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: свойства собраны вручную.
"""

from __future__ import annotations

import pandas as pd

from explain import event_link as el


def test_i3_dated_and_event() -> None:
    t0 = pd.Timestamp("2024-06-10")
    table = pd.DataFrame(
        {
            "qid": ["Qcup", "Qcup", "Qold", "Qgig"],
            "t0": [t0] * 4,
            "target": ["DE", "FR", "DE", "FR"],
        }
    )
    events = pd.DataFrame(
        [
            ("Qcup", "P580", "2024-06-14T00:00:00Z"),  # турнир через 4 дня
            ("Qold", "P585", "2023-01-01T00:00:00Z"),  # давно
            (
                "Qold",
                "P580",
                "1562-01-01T00:00:00Z",
            ),  # вне наносекундного типа pandas — отбрасывается
            ("Qgig", "P585", "2024-06-01T00:00:00Z"),  # 9 дней назад
            ("Qgig", "P276", "Qparis"),
            ("Qparis", "_place_P17", "Q142"),
            ("Qparis", "_place_P17", "Q999"),  # у места две страны — не ломает сопоставление
        ],
        columns=["qid", "prop", "value"],
    )
    p17 = pd.DataFrame({"qid": ["Qcup"], "value": ["Q183"]})
    out = el.add_i3(table, events, {"DE": "Q183", "FR": "Q142"}, p17)
    assert out["i3_dated"].tolist() == [1, 1, 0, 1]
    assert out["i3_event"].tolist() == [1, 0, 0, 1]  # Qcup — в DE, не во FR; Qgig — место во FR
