"""Загрузчик третьего варианта: Wikimedia `top` по языковому разделу — топ статей раздела за день (протокол 0004).

    python -m collect.wikimedia_topproject --from 2021-01-01 --to 2025-01-08 --workers 1

Источник: `https://wikimedia.org/api/rest_v1/metrics/pageviews/top/{раздел}/all-access/{гггг/мм/дд}`. Тот же трафик
Википедии, но **география — по языку, а не по стране**: de.wikipedia — это Германия, Австрия и Швейцария; en —
весь англоязычный мир; uk — только часть Украины (многие читают ru). Просмотры точные, без шума и округления,
глубина — топ-1000 статей раздела.

Разделы — `PROJECTS`. В протоколе 0004 пары «раздел ≈ страна» — de/DE, fr/FR, pl/PL, uk/UA. en и nl загружаются
для полноты: у en страны не различить, nl делит BE с fr. Файл дня — `snapshots/wikimedia_top_per_project/
date=YYYY-MM-DD.parquet` (`project, article, views, rank`), рядом `manifest.jsonl`. Раздел без ответа — состояние,
не ноль (TM-5). Сеть и повторы — как в `collect.wikimedia_top`.

@invariant: данные не правятся; запись parquet атомарна; дни резерва 01.01–31.05.2026 не запрашиваются
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect import wikimedia_top as wt
from collect.config import Settings

log = logging.getLogger("collect.wikimedia_topproject")
BASE_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/"
PROJECTS = (
    "de.wikipedia",
    "fr.wikipedia",
    "pl.wikipedia",
    "uk.wikipedia",
    "en.wikipedia",
    "nl.wikipedia",
)
RESERVE = (date(2026, 1, 1), date(2026, 5, 31))


def snapshot_dir(data_dir: Path) -> Path:
    return data_dir / "snapshots" / "wikimedia_top_per_project"


def snapshot_path(data_dir: Path, day: date) -> Path:
    return snapshot_dir(data_dir) / f"date={day.isoformat()}.parquet"


def manifest_path(data_dir: Path) -> Path:
    return snapshot_dir(data_dir) / "manifest.jsonl"


def read_manifest(data_dir: Path) -> dict[str, wt.TopManifestRow]:
    rows: dict[str, wt.TopManifestRow] = {}
    path = manifest_path(data_dir)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = wt.TopManifestRow(**json.loads(line))
                rows[row.day] = row
    return rows


def parse(payload: bytes, project: str) -> pd.DataFrame:
    items = json.loads(payload)["items"]
    arts = items[0]["articles"] if items else []
    df = pd.DataFrame(arts, columns=["article", "views", "rank"])
    df.insert(0, "project", project)
    return df.astype({"views": "int64", "rank": "int32"})


def ingest_day(client, data_dir: Path, day: date) -> wt.TopManifestRow:
    if RESERVE[0] <= day <= RESERVE[1]:
        raise ValueError(f"{day}: резерв итоговой проверки не запрашивается")
    now = datetime.now(UTC).isoformat(timespec="seconds")
    frames, missing = [], []
    for project in PROJECTS:
        content = wt.fetch_or_none(client, f"{BASE_URL}{project}/all-access/{day:%Y/%m/%d}")
        if content is None:
            missing.append(project)
        else:
            frames.append(parse(content, project))
    if frames:
        wm.write_parquet_atomic(pd.concat(frames, ignore_index=True), snapshot_path(data_dir, day))
    status = "ok" if not missing else "missing_countries"
    return wt.TopManifestRow(day=day.isoformat(), status=status, countries=len(frames),
                             rows=sum(len(f) for f in frames), missing=missing, fetched_at=now)  # fmt: skip


def run(first: date, last: date, workers: int) -> int:
    settings = Settings.load()
    data_dir = settings.data_dir
    done = {d for d, r in read_manifest(data_dir).items() if r.status == "ok"}
    days = [first + timedelta(n) for n in range((last - first).days + 1)]
    todo = [d for d in days if d.isoformat() not in done and not (RESERVE[0] <= d <= RESERVE[1])]
    log.info("дней %d, к загрузке %d", len(days), len(todo))
    snapshot_dir(data_dir).mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failed = 0

    def add(row: wt.TopManifestRow) -> None:
        with lock, manifest_path(data_dir).open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")

    with wm.make_client(settings.user_agent) as client:

        def work(day: date) -> None:
            nonlocal failed
            try:
                add(ingest_day(client, data_dir, day))
            except Exception as exc:  # noqa: BLE001 — сбой дня записан, повторный запуск его догрузит
                failed += 1
                add(wt.TopManifestRow(day=day.isoformat(), status="error",
                                      fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                                      detail=f"{exc.__class__.__name__}: {exc}"[:300]))  # fmt: skip

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, _ in enumerate(pool.map(work, todo), 1):
                if n % 100 == 0:
                    log.info("обработано %d из %d", n, len(todo))
    log.info("готово; ошибок: %d", failed)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Загрузка Wikimedia top по разделам в parquet")
    ap.add_argument("--from", dest="first", type=date.fromisoformat, default=wt.FIRST_DAY)
    ap.add_argument("--to", dest="last", type=date.fromisoformat, default=wt.LAST_DAY)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return run(args.first, args.last, max(1, min(args.workers, 3)))


if __name__ == "__main__":
    raise SystemExit(main())
