"""Тождество для источника без QID: (раздел, название статьи) → QID через API Википедии (протокол 0004).

    python -m identity.titles        # все названия из снимков top-per-country, которых ещё нет в таблице

`top-per-country` и `top` по разделам отдают название статьи, а не ключ Wikidata. Название переводится в QID запросом к API
раздела (`action=query&prop=pageprops&ppprop=wikibase_item&redirects=1`), по 50 названий за раз: API
нормализует название, проходит перенаправление и возвращает `wikibase_item` итоговой страницы. Модель не
участвует (TM-3): это детерминированный справочник Википедии.

**Свойство качества, которое здесь появляется (и измеряется):** тождество ставится по состоянию Википедии на
день запроса (2026), а не на день просмотра. Переименованную статью выручает перенаправление. Удалённая статья
или служебная страница («Заглавная», «Служебная:Поиск») остаётся без QID. Её строки не входят в события и
считаются (TM-5).

Результат — `derived/titles/qid_map.parquet`: `project, article, qid` (пусто — нет QID), `resolved_at`. Таблица
только дополняется.

@invariant: модель не вызывается; уже сопоставленные названия повторно не запрашиваются
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect import wikimedia_top as wt
from collect.config import Settings
from identity import qid as qid_mod

log = logging.getLogger("identity.titles")
BATCH = 50
#: Пауза между запросами и шаг нарастающей паузы при отказе (правила API Википедии: не торопиться).
GAP_S = 0.2
PAUSE_S = 5.0
CHECKPOINT = 500


def map_path(data_dir: Path) -> Path:
    return data_dir / "derived" / "titles" / "qid_map.parquet"


def resolve_payload(asked: list[str], payload: dict) -> dict[str, str | None]:
    """Ответ API → {название как спрашивали: QID или None}; нормализация и перенаправление учтены."""
    q = payload.get("query", {})
    norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
    redir = {r["from"]: r["to"] for r in q.get("redirects", [])}
    qid_of = {
        p["title"]: (p.get("pageprops") or {}).get("wikibase_item") for p in q.get("pages", [])
    }
    out = {}
    for title in asked:
        t = norm.get(title, title)
        t = redir.get(t, t)
        out[title] = qid_of.get(t)
    return out


class Throttled(RuntimeError):
    """Раздел попросил подождать (429, 5xx или maxlag)."""


def resolve_batch(client, project: str, titles: list[str], tries: int = 6) -> dict[str, str | None]:
    """Одна пачка с повторами: 429 и 5xx ждут `Retry-After` (иначе нарастающую паузу), `maxlag` — тоже."""
    url = f"https://{project}.org/w/api.php"
    data = {"action": "query", "prop": "pageprops", "ppprop": "wikibase_item", "redirects": 1,
            "format": "json", "formatversion": 2, "maxlag": 5, "titles": "|".join(titles)}  # fmt: skip
    for attempt in range(1, tries + 1):
        resp = client.post(url, data=data)
        wait = float(resp.headers.get("retry-after") or PAUSE_S * attempt)
        if resp.status_code == 429 or resp.status_code >= 500:
            log.warning("%s: HTTP %d, пауза %.0f с", project, resp.status_code, wait)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("error", {}).get("code") == "maxlag":
            time.sleep(wait)
            continue
        return resolve_payload(titles, payload)
    raise Throttled(f"{project}: нет ответа после {tries} попыток")


def batches(items: list[str], size: int = BATCH) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def snapshot_files(data_dir: Path) -> list[Path]:
    """Снимки источников с названиями статей: top-per-country и top по разделам."""
    from collect import wikimedia_topproject as wp

    return sorted(wt.snapshot_dir(data_dir).glob("date=*.parquet")) + sorted(
        wp.snapshot_dir(data_dir).glob("date=*.parquet")
    )


def wanted_titles(data_dir: Path) -> pd.DataFrame:
    """Уникальные (project, article) разделов Википедии из всех снимков с названиями."""
    seen = set()
    for path in snapshot_files(data_dir):
        df = pd.read_parquet(path, columns=["project", "article"])
        df = df[df["project"].str.endswith(".wikipedia")]
        seen.update(zip(df["project"], df["article"], strict=True))
    return pd.DataFrame(sorted(seen), columns=["project", "article"])


def save(path: Path, have: pd.DataFrame, found: list[tuple], now: str) -> pd.DataFrame:
    new = pd.DataFrame(found, columns=["project", "article", "qid"]).assign(resolved_at=now)
    out = pd.concat([have, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    qid_mod.write_atomic(out, path)
    return out


def run(data_dir: Path, user_agent: str) -> pd.DataFrame:
    """Сопоставить новые названия; таблица сохраняется каждые CHECKPOINT пачек (прерывание не теряет работу)."""
    path = map_path(data_dir)
    have = (
        pd.read_parquet(path)
        if path.is_file()
        else pd.DataFrame(columns=["project", "article", "qid", "resolved_at"])
    )
    known = set(zip(have["project"], have["article"], strict=True))
    todo = wanted_titles(data_dir)
    todo = todo[
        [(p, a) not in known for p, a in zip(todo["project"], todo["article"], strict=True)]
    ]
    log.info("названий к сопоставлению: %d", len(todo))
    jobs = [(p, b) for p, g in todo.groupby("project") for b in batches(g["article"].tolist())]
    now = datetime.now(UTC).isoformat(timespec="seconds")
    found: list[tuple[str, str, str | None]] = []
    with wm.make_client(user_agent) as client:
        for n, (project, titles) in enumerate(jobs, 1):
            try:
                res = resolve_batch(client, project, titles)
                found.extend((project, t, res.get(t)) for t in titles)
            except Exception as exc:  # noqa: BLE001 — пачка без ответа не записывается и будет повторена следующим запуском
                log.warning("%s: %s", project, exc)
            time.sleep(GAP_S)
            if n % CHECKPOINT == 0:
                have, found = save(path, have, found, now), []
                log.info("пачек %d из %d", n, len(jobs))
    return save(path, have, found, now)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    s = Settings.load()
    out = run(s.data_dir, s.user_agent)
    sys.stdout.write(f"названий {len(out)}, с QID {out['qid'].notna().mean():.1%}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
