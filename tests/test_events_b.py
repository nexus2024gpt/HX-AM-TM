"""События B: панель по названиям → QID, присутствие по строкам, правила A без порога; замок держит закрытые дни.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ: снимки B и словарь названий собраны вручную.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from collect import wikimedia as wm
from collect import wikimedia_top as wt
from lock.registry import LockedData
from world import events_b as eb


def _setup(tmp_path, monkeypatch, days: int = 45) -> date:
    first = date(2023, 3, 1)
    monkeypatch.setattr(eb.scope, "countries", lambda _d, _c=("full",): ("DE", "FR"))
    titles = tmp_path / "derived" / "titles"
    titles.mkdir(parents=True)
    pd.DataFrame({"project": ["de.wikipedia", "fr.wikipedia", "de.wikipedia", "de.wikipedia"],
                  "article": ["Base", "Base_fr", "Neu", "Ohne"], "qid": ["Q1", "Q1", "Q2", None]}
                 ).to_parquet(titles / "qid_map.parquet")  # fmt: skip
    for n in range(days):
        day = first + timedelta(n)
        rows = [("DE", "de.wikipedia", "Base", 2000, 1), ("FR", "fr.wikipedia", "Base_fr", 1500, 1),
                ("DE", "de.wikipedia", "Ohne", 1200, 2)]  # fmt: skip
        if n in (40, 41):  # новое явление в DE: два дня подряд — подтверждено
            rows.append(("DE", "de.wikipedia", "Neu", 1300, 3))
        df = pd.DataFrame(
            rows, columns=["country_code", "project", "article", "views_ceil", "rank"]
        )
        wm.write_parquet_atomic(df, wt.snapshot_path(tmp_path, day))
    return first


def test_event_from_list_entry(tmp_path, monkeypatch) -> None:
    first = _setup(tmp_path, monkeypatch)
    eb.build(tmp_path, first, first + timedelta(44))
    ev = pd.concat(pd.read_parquet(p) for p in eb.events_dir(tmp_path).glob("*.parquet"))
    new = ev[ev["qid"] == "Q2"]
    assert len(new) == 1 and new["country_code"].item() == "DE"
    assert new["confirmed_day"].notna().item()
    assert "Q0" not in set(ev["qid"])  # строка без QID не входит


def test_locked_days_refused(tmp_path, monkeypatch) -> None:
    _setup(tmp_path, monkeypatch, days=1)
    with pytest.raises(LockedData):
        eb.build(tmp_path, date(2022, 12, 1), date(2023, 1, 10))
