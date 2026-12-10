"""Загрузчик второго источника: Wikimedia `top-per-country` — топ-1000 статей по стране и дню (протокол 0004).

    python -m collect.wikimedia_top --from 2021-01-01 --to 2025-01-08 --workers 3

Источник: `https://wikimedia.org/api/rest_v1/metrics/pageviews/top-per-country/{страна}/all-access/{гггг/мм/дд}`.
Тот же трафик Википедии, что и `country_project_page`, но **другое качество данных**: только 1000 самых
просматриваемых статей страны за день (глубина), просмотры округлены вверх до сотни (`views_ceil`), шума
приватности нет. Ряд опубликован с 01.01.2021 по 08.01.2025 (замер 08.12.2026); позже источник не обновляется.

Загрузчик **ничего не считает и не чинит** — как `collect.wikimedia`. В `snapshots/wikimedia_top_per_country/`
он пишет `date=YYYY-MM-DD.parquet` со строками всех стран `COUNTRIES` (`country_code, project, article,
views_ceil, rank`), а в `manifest.jsonl` — по строке на день: статус, число стран с данными, строк, время. Страна
без ответа (404) — состояние `missing_countries`, не ноль (TM-5). Повторный запуск дни `ok` пропускает.
Название статьи → QID — отдельный шаг (`identity.titles`).

@invariant: данные не правятся; запись parquet атомарна
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings

log = logging.getLogger("collect.wikimedia_top")
BASE_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/top-per-country/"
COUNTRIES = ("NL", "BE", "DE", "GB", "US", "FR", "PL", "UA")
FIRST_DAY = date(2021, 1, 1)
LAST_DAY = date(2025, 1, 8)


@dataclass(frozen=True)
class TopManifestRow:
    day: str
    status: str  # ok | missing_countries | error
    countries: int = 0
    rows: int = 0
    missing: list[str] = field(default_factory=list)
    fetched_at: str = ""
    detail: str = ""


def snapshot_dir(data_dir: Path) -> Path:
    return data_dir / "snapshots" / "wikimedia_top_per_country"


def snapshot_path(data_dir: Path, day: date) -> Path:
    return snapshot_dir(data_dir) / f"date={day.isoformat()}.parquet"


def manifest_path(data_dir: Path) -> Path:
    return snapshot_dir(data_dir) / "manifest.jsonl"


def read_manifest(data_dir: Path) -> dict[str, TopManifestRow]:
    rows: dict[str, TopManifestRow] = {}
    path = manifest_path(data_dir)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = TopManifestRow(**json.loads(line))
                rows[row.day] = row
    return rows


#: API под нагрузкой отвечает 404 и на существующие дни (замер 08–10.12.2026): 404 засчитывается как пропуск
#: только после стольких повторов с паузой.
NOT_FOUND_RETRIES = 3
NOT_FOUND_PAUSE_S = 3.0


def fetch_or_none(client, url: str) -> bytes | None:
    """Как `wm.fetch_bytes`, но 404 перепроверяется: ложный 404 под нагрузкой не становится пропуском."""
    for attempt in range(NOT_FOUND_RETRIES + 1):
        content = wm.fetch_bytes(client, url)
        if content is not None:
            return content
        if attempt < NOT_FOUND_RETRIES:
            time.sleep(NOT_FOUND_PAUSE_S * (attempt + 1))
    return None


def parse(payload: bytes, country: str) -> pd.DataFrame:
    """Ответ API → строки (country_code, project, article, views_ceil, rank)."""
    items = json.loads(payload)["items"]
    arts = items[0]["articles"] if items else []
    df = pd.DataFrame(arts, columns=["article", "project", "views_ceil", "rank"])
    df.insert(0, "country_code", country)
    return df.astype({"views_ceil": "int64", "rank": "int32"})


def ingest_day(client, data_dir: Path, day: date) -> TopManifestRow:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    frames, missing = [], []
    for cc in COUNTRIES:
        content = fetch_or_none(client, f"{BASE_URL}{cc}/all-access/{day:%Y/%m/%d}")
        if content is None:
            missing.append(cc)
        else:
            frames.append(parse(content, cc))
    if frames:
        wm.write_parquet_atomic(pd.concat(frames, ignore_index=True), snapshot_path(data_dir, day))
    rows = sum(len(f) for f in frames)
    status = "ok" if not missing else "missing_countries"
    return TopManifestRow(day=day.isoformat(), status=status, countries=len(frames), rows=rows,
                          missing=missing, fetched_at=now)  # fmt: skip


def run(first: date, last: date, workers: int) -> int:
    settings = Settings.load()
    data_dir = settings.data_dir
    done = {d for d, r in read_manifest(data_dir).items() if r.status == "ok"}
    days = [first + timedelta(n) for n in range((last - first).days + 1)]
    todo = [d for d in days if d.isoformat() not in done]
    log.info(
        "дней %d, уже загружено %d, к загрузке %d", len(days), len(days) - len(todo), len(todo)
    )
    snapshot_dir(data_dir).mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failed = 0

    def add(row: TopManifestRow) -> None:
        with lock, manifest_path(data_dir).open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")

    with wm.make_client(settings.user_agent) as client:

        def work(day: date) -> None:
            nonlocal failed
            try:
                add(ingest_day(client, data_dir, day))
            except Exception as exc:  # noqa: BLE001 — сбой дня записан, остальные идут дальше
                failed += 1
                add(TopManifestRow(day=day.isoformat(), status="error",
                                   fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                                   detail=f"{exc.__class__.__name__}: {exc}"[:300]))  # fmt: skip

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, _ in enumerate(pool.map(work, todo), 1):
                if n % 50 == 0:
                    log.info("обработано %d из %d", n, len(todo))
    log.info("готово; ошибок: %d", failed)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Загрузка Wikimedia top-per-country в parquet")
    ap.add_argument("--from", dest="first", type=date.fromisoformat, default=FIRST_DAY)
    ap.add_argument("--to", dest="last", type=date.fromisoformat, default=LAST_DAY)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return run(args.first, args.last, max(1, min(args.workers, 4)))


if __name__ == "__main__":
    raise SystemExit(main())
