"""Загрузчик второго источника: Wikimedia `top-per-country` — топ-1000 статей по стране и дню (протокол 0004).

    python -m collect.wikimedia_top --from 2021-01-01 --to 2025-01-08 --workers 3
    python -m collect.wikimedia_top --countries visible   # все полностью видимые страны (45, этап 1)

Источник: `https://wikimedia.org/api/rest_v1/metrics/pageviews/top-per-country/{страна}/all-access/{гггг/мм/дд}`.
Тот же трафик Википедии, что и `country_project_page`, но **другое качество данных**: только 1000 самых
просматриваемых статей страны за день (глубина), просмотры округлены вверх до сотни (`views_ceil`), шума
приватности нет. Ряд опубликован с 01.01.2021 и обновляется по сей день: замер 11.12.2026 нашёл данные за
09.01.2025, 15.06.2025, 01.06.2026, 08.12.2026, 10.12.2026 (прежний замер 08.12.2026 «по 08.01.2025» — по
ложным 404 под нагрузкой). Загрузчик по умолчанию берёт 01.01.2021 – 08.01.2025; дни с 01.06.2026 — набор
подтверждения под печатью `bc-2026-06`, 01.01–31.05.2026 — резерв.

Загрузчик **ничего не считает и не чинит** — как `collect.wikimedia`. В `snapshots/wikimedia_top_per_country/`
он пишет `date=YYYY-MM-DD.parquet` со строками всех стран `COUNTRIES` (`country_code, project, article,
views_ceil, rank`), а в `manifest.jsonl` — по строке на день: статус, число стран с данными, строк, время. Страна
без ответа (404) — состояние `missing_countries`, не ноль (TM-5). Повторный запуск дни `ok` пропускает.
Название статьи → QID — отдельный шаг (`identity.titles`).

**Дозагрузка** (этап 1 концепции, 10.12.2026): набор стран расширяется без правки собранного. Для дня
читается, какие страны уже есть в файле; запрашиваются только недостающие, и файл переписывается атомарно —
прежние строки остаются как были. День догружается, пока в нём нет всех запрошенных стран.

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


def present_keys(path: Path, column: str) -> set[str]:
    """Какие страны (разделы) уже лежат в файле дня."""
    if not path.is_file():
        return set()
    return set(pd.read_parquet(path, columns=[column])[column].unique())


def extend_day(client, path: Path, keys, column: str, url_for, parse_one) -> TopManifestRow:
    """Догрузить в файл дня недостающие ключи; прежние строки не меняются. Общая часть B и C."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    have = present_keys(path, column)
    frames, missing = [], []
    for key in [k for k in keys if k not in have]:
        content = fetch_or_none(client, url_for(key))
        if content is None:
            missing.append(key)
        else:
            frames.append(parse_one(content, key))
    if frames:
        old = [pd.read_parquet(path)] if have else []
        wm.write_parquet_atomic(pd.concat(old + frames, ignore_index=True), path)
    total = len(have) + len(frames)
    rows = len(pd.read_parquet(path, columns=[column])) if total else 0
    status = "ok" if not missing else "missing_countries"
    return TopManifestRow(day=path.stem.removeprefix("date="), status=status, countries=total,
                          rows=rows, missing=missing, fetched_at=now)  # fmt: skip


def ingest_day(client, data_dir: Path, day: date, countries=COUNTRIES) -> TopManifestRow:
    return extend_day(
        client, snapshot_path(data_dir, day), countries, "country_code",
        lambda cc: f"{BASE_URL}{cc}/all-access/{day:%Y/%m/%d}", parse,
    )  # fmt: skip


def todo_days(days, path_for, keys, column: str) -> list[date]:
    """Дни, в файлах которых есть не все запрошенные ключи."""
    need = set(keys)
    return [d for d in days if not need <= present_keys(path_for(d), column)]


def run(first: date, last: date, workers: int, countries=COUNTRIES) -> int:
    settings = Settings.load()
    data_dir = settings.data_dir
    days = [first + timedelta(n) for n in range((last - first).days + 1)]
    todo = todo_days(days, lambda d: snapshot_path(data_dir, d), countries, "country_code")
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
                add(ingest_day(client, data_dir, day, countries))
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
    ap.add_argument("--countries", default=",".join(COUNTRIES),
                    help="коды через запятую или visible — полностью видимые страны (countries.visibility)")  # fmt: skip
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.countries == "visible":
        from world import scope

        countries = scope.countries(Settings.load().data_dir, ("full",))
    else:
        countries = tuple(args.countries.split(","))
    return run(args.first, args.last, max(1, min(args.workers, 4)), countries)


if __name__ == "__main__":
    raise SystemExit(main())
