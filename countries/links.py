"""Страна в Wikidata: её элемент (QID) и соседи по границе — основа признака I2 «связь со страной» (концепция §6.1).

    python -m countries.links          # derived/countries/links.parquet для всех стран мира с кодом ISO

Источник — WDQS: элемент с кодом ISO 3166-1 alpha-2 (P297) и его соседи по общей границе (P47 — в Wikidata
**и сухопутной, и морской**: у TW соседи CN, JP, PH). Один запрос на все страны. Сосед без своего кода
берётся через его государство (P17): Германия граничит с «Нидерландами» Q55, а код NL — у «Королевства
Нидерландов» Q29999 (замер 11.12.2026). Обход через P17 — только если сам сосед — «страна» (Q6256), а не любая
территория. Морские границы заморских владений P47 записывает как границы государства: у GB соседи AR, CU,
CY, VE (замер 11.12.2026). Определение не чистится руками: для I2 сосед — слабый уровень связи, своя страна —
сильный; отделяется ли слабый от шума, решает прирост информации, а не список.
Граница в Wikidata бывает записана только с одной стороны, поэтому соседство симметризуется: A и B
соседи, если хоть один из них называет другого. Если у кода ISO в Wikidata несколько элементов (историческое и нынешнее
государство), берётся тот, у кого нет даты прекращения (P576); если и таких несколько — тот, что «страна» (Q6256) или «суверенное государство» (Q3624078): у CY код есть и у острова
Кипр (Q644636), замер 11.12.2026. Неоднозначность после этого — ошибка, а не выбор наугад.

**Дата знания.** Границы и коды стран за 2023–2025 почти не меняются, но P47 — утверждение «на сегодня» (замер
дня запроса). Для разведки годится; как вход прогноза на ступени проверки — по замеру `trends.wikidata_asof`
и решению в протоколе (концепция §5.2).

Выход: строки (iso, qid, neighbor_iso).

@invariant: только чтение WDQS; страна без соседей — строка с пустым `neighbor_iso`, не пропуск
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from trends import wikidata as wd

log = logging.getLogger(__name__)

QUERY = """SELECT ?iso ?c ?state ?niso WHERE {
  ?c wdt:P297 ?iso .
  FILTER NOT EXISTS { ?c wdt:P576 ?ended }
  BIND(EXISTS { ?c wdt:P31 ?t . VALUES ?t { wd:Q6256 wd:Q3624078 } } AS ?state)
  OPTIONAL {
    ?c wdt:P47 ?n . FILTER NOT EXISTS { ?n wdt:P576 ?nended }
    { ?n wdt:P297 ?niso } UNION {
      FILTER NOT EXISTS { ?n wdt:P297 ?own } ?n wdt:P31 wd:Q6256 ; wdt:P17 ?k . ?k wdt:P297 ?niso
    }
  }
}"""


def links_path(data_dir: Path) -> Path:
    return data_dir / "derived" / "countries" / "links.parquet"


def parse(payload: dict) -> pd.DataFrame:
    rows = [
        (
            b["iso"]["value"],
            b["c"]["value"].rsplit("/", 1)[-1],
            b.get("state", {}).get("value") == "true",
            b.get("niso", {}).get("value"),
        )
        for b in payload["results"]["bindings"]
    ]
    frame = pd.DataFrame(rows, columns=["iso", "qid", "state", "neighbor_iso"]).drop_duplicates()
    many = frame.groupby("iso")["qid"].transform("nunique") > 1
    frame = frame[
        ~many | frame["state"]
    ]  # из нескольких элементов кода — только «страна» или государство
    return frame.drop(columns="state").reset_index(drop=True)


def country_qids(links: pd.DataFrame) -> dict[str, str]:
    """ISO → QID; у кода с несколькими элементами — ошибка (надо решить, какой берётся)."""
    pairs = links[["iso", "qid"]].drop_duplicates()
    dup = pairs[pairs["iso"].duplicated(keep=False)]
    if len(dup):
        raise ValueError(f"у кодов ISO несколько элементов: {sorted(set(dup['iso']))}")
    return dict(zip(pairs["iso"], pairs["qid"], strict=True))


def neighbors(links: pd.DataFrame) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {iso: set() for iso in links["iso"].unique()}
    for iso, n in links.dropna(subset=["neighbor_iso"])[["iso", "neighbor_iso"]].itertuples(
        index=False
    ):
        if n != iso:
            out[iso].add(n)
            out.setdefault(n, set()).add(iso)  # граница, записанная с одной стороны
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = Settings.load()
    with wm.make_client(settings.user_agent) as client:
        resp = client.post(wd.ENDPOINT, data={"query": QUERY, "format": "json"})
        resp.raise_for_status()
    links = parse(resp.json())
    country_qids(links)  # проверка однозначности до записи
    path = links_path(settings.data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    wm.write_parquet_atomic(links, path)
    n_iso = links["iso"].nunique()
    no_n = sum(1 for v in neighbors(links).values() if not v)
    sys.stdout.write(f"{path}: стран {n_iso}, без соседей {no_n}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
