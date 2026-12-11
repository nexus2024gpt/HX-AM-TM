"""Свойства явлений из Wikidata для разметки трендов (концепция §5, этап 3).

    python -m trends.wikidata              # явления эпизодов с подтверждённым стартом (θ = 90), докачка

Берутся только **свойства, не меняющиеся во времени** (правило момента знания, концепция §5.2): класс (P31),
жанр (P136), вид спорта (P641), страна происхождения (P495), страна (P17), гражданство (P27), дата смерти (P570),
дата публикации (P577). Число языковых разделов, связи и описания меняются — их значение «на сегодня» было бы
утечкой будущего, они не берутся.

Запрос — SPARQL к `query.wikidata.org` пачками по `BATCH` ключей; ответ — длинная таблица `qid, prop, value`
(значение — QID или дата). Модель не участвует (TM-3). Таблица `derived/wikidata/claims.parquet` дополняется
частями; уже спрошенные ключи (в том числе без свойств — `asked.parquet`) повторно не запрашиваются.

@invariant: модель не вызывается; запрашиваются только свойства из `PROPS`
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from trends.registry import registry_path

log = logging.getLogger("trends.wikidata")
ENDPOINT = "https://query.wikidata.org/sparql"
PROPS = ("P31", "P136", "P641", "P495", "P17", "P27", "P570", "P577")
BATCH = 400
#: Правила WDQS: не больше нескольких запросов в секунду и ожидание по Retry-After при 429.
GAP_S = 1.0
RETRIES = 6
CHECKPOINT = 25


def wikidata_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "wikidata"


def query(qids: list[str], props_list: tuple[str, ...] = PROPS) -> str:
    values = " ".join(f"wd:{q}" for q in qids)
    props = " ".join(f"wdt:{p}" for p in props_list)
    return (
        f"SELECT ?item ?prop ?value WHERE {{ VALUES ?item {{ {values} }} VALUES ?prop {{ {props} }} "
        "?item ?prop ?value . }"
    )


def parse(payload: dict) -> pd.DataFrame:
    rows = []
    for b in payload["results"]["bindings"]:
        value = b["value"]["value"]
        if b["value"]["type"] == "uri":
            value = value.rsplit("/", 1)[-1]
        rows.append(
            (b["item"]["value"].rsplit("/", 1)[-1], b["prop"]["value"].rsplit("/", 1)[-1], value)
        )
    return pd.DataFrame(rows, columns=["qid", "prop", "value"])


def fetch(client: httpx.Client, qids: list[str], props: tuple[str, ...] = PROPS) -> pd.DataFrame:
    for attempt in range(RETRIES):
        resp = client.post(ENDPOINT, data={"query": query(qids, props), "format": "json"})
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = float(resp.headers.get("Retry-After", 0) or 0) or 10 * (attempt + 1)
            log.info("WDQS %d, жду %.0f с", resp.status_code, wait)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return parse(resp.json())
    raise RuntimeError(f"WDQS не ответил за {RETRIES} попыток")


def wanted(data_dir: Path, theta: int = 90) -> list[str]:
    table = pd.read_parquet(registry_path(data_dir, theta), columns=["qid", "t0"])
    return sorted(table.loc[table["t0"].notna(), "qid"].unique())


def _append(path: Path, frame: pd.DataFrame) -> None:
    if path.is_file():
        frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
    wm.write_parquet_atomic(frame, path)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings.load()
    out = wikidata_dir(settings.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    asked_path, claims_path = out / "asked.parquet", out / "claims.parquet"
    asked = set(pd.read_parquet(asked_path)["qid"]) if asked_path.is_file() else set()
    todo = [q for q in wanted(settings.data_dir) if q not in asked]
    log.info("явлений к запросу %d (уже спрошено %d)", len(todo), len(asked))
    claims, done = [], []
    with wm.make_client(settings.user_agent) as client:
        for n, start in enumerate(range(0, len(todo), BATCH), 1):
            part = todo[start : start + BATCH]
            claims.append(fetch(client, part))
            done.extend(part)
            time.sleep(GAP_S)
            if n % CHECKPOINT == 0 or start + BATCH >= len(todo):
                _append(claims_path, pd.concat(claims, ignore_index=True))
                _append(asked_path, pd.DataFrame({"qid": done}))
                claims, done = [], []
                log.info("спрошено %d из %d", min(start + BATCH, len(todo)), len(todo))
    sys.stdout.write(f"{claims_path}: готово\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
