"""Тождество для источника без QID: (раздел, название статьи) → QID через API Википедии (протокол 0004).

    python -m identity.titles        # все названия из снимков top-per-country, которых ещё нет в таблице

`top-per-country` отдаёт название статьи, а не ключ Wikidata. Название переводится в QID запросом к API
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
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect import wikimedia_top as wt
from collect.config import Settings
from identity import qid as qid_mod

log = logging.getLogger("identity.titles")
BATCH = 50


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


def resolve_batch(client, project: str, titles: list[str]) -> dict[str, str | None]:
    url = f"https://{project}.org/w/api.php"
    resp = client.post(url, data={"action": "query", "prop": "pageprops", "ppprop": "wikibase_item", "redirects": 1,
                                  "format": "json", "formatversion": 2, "maxlag": 5, "titles": "|".join(titles)})  # fmt: skip
    resp.raise_for_status()
    return resolve_payload(titles, resp.json())


def batches(items: list[str], size: int = BATCH) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def wanted_titles(data_dir: Path) -> pd.DataFrame:
    """Уникальные (project, article) из всех снимков top-per-country."""
    seen = set()
    for path in sorted(wt.snapshot_dir(data_dir).glob("date=*.parquet")):
        df = pd.read_parquet(path, columns=["project", "article"])
        seen.update(zip(df["project"], df["article"], strict=True))
    return pd.DataFrame(sorted(seen), columns=["project", "article"])


def run(data_dir: Path, user_agent: str, workers: int = 3) -> pd.DataFrame:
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

        def work(job):
            project, titles = job
            try:
                res = resolve_batch(client, project, titles)
            except Exception as exc:  # noqa: BLE001 — пачка без ответа останется несопоставленной и будет повторена
                log.warning("%s: %s", project, exc.__class__.__name__)
                return []
            return [(project, t, res.get(t)) for t in titles]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, part in enumerate(pool.map(work, jobs), 1):
                found.extend(part)
                if n % 500 == 0:
                    log.info("пачек %d из %d", n, len(jobs))
    new = pd.DataFrame(found, columns=["project", "article", "qid"]).assign(resolved_at=now)
    out = pd.concat([have, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    qid_mod.write_atomic(out, path)
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    s = Settings.load()
    out = run(s.data_dir, s.user_agent)
    sys.stdout.write(f"названий {len(out)}, с QID {out['qid'].notna().mean():.1%}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
