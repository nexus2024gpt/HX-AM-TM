"""Загрузчик дневных файлов Wikimedia `country_project_page` в parquet (шаги 1 и 3 метода, протокол 0001).

    python -m collect.wikimedia --from 2023-02-06 --to 2025-06-30 --workers 3

Источник: https://analytics.wikimedia.org/published/datasets/country_project_page/ — по файлу
`YYYY-MM-DD.tsv` в сутки, колонки: страна, код страны, проект, page_id, название, QID, просмотры.
Просмотры — с дифференциальной приватностью (гауссов шум), порог публикации зависит от риска страны
(90 / 550 / 1000), США до 20.09.2023 опубликованы другим, малым набором, а часть дней пропущена самим
источником. Поэтому загрузчик **ничего не считает и не чинит**: он сохраняет данные как есть и
записывает в манифест, что именно получилось.

Что делает:
  - в `TM_DATA_DIR/snapshots/wikimedia_country_project_page/date=YYYY-MM-DD.parquet` кладёт строки
    **всех стран** с непустым QID (набор стран протокола может быть пересмотрен — перекачивать
    35 ГБ незачем); строки без QID считаются и в файл не идут (протокол §3);
  - в `manifest.jsonl` рядом дописывает по строке на день: статус, хэш содержимого (sha256), число
    строк (всего / без QID / оставлено), число стран, время загрузки. День, которого нет в
    индексе источника, получает статус `missing_remote` — это состояние, не ноль (TM-5);
  - повторный запуск безопасен: дни со статусом `ok` пропускаются (приём идемпотентен).

Сеть: проверка TLS остаётся включённой, сертификаты — из хранилища Windows (Avast подменяет
корневой; `certifi` его не знает). Не больше `--workers` одновременных запросов, повторы с паузой.

@invariant: данные не правятся и не удаляются; запись parquet атомарна (временный файл → rename)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from collect.config import Settings

log = logging.getLogger("collect.wikimedia")

BASE_URL = "https://analytics.wikimedia.org/published/datasets/country_project_page/"
FIRST_DAY = date(2023, 2, 6)
COLUMNS = ["country", "country_code", "project", "page_id", "title", "qid", "views"]
#: Что сохраняем: название страницы не нужно (тождество — по QID) и занимает половину места.
KEEP = ["country_code", "project", "page_id", "qid", "views"]
RETRIES = 4
PAUSE_S = 5.0

_INDEX_RE = re.compile(r'href="(\d{4}-\d{2}-\d{2})\.tsv"')


@dataclass(frozen=True)
class ManifestRow:
    """Одна запись манифеста: что случилось с одним днём."""

    day: str
    status: str  # ok | missing_remote | empty_remote | error
    sha256: str = ""
    bytes: int = 0
    rows_total: int = 0
    rows_no_qid: int = 0
    rows_kept: int = 0
    countries: int = 0
    fetched_at: str = ""
    detail: str = ""


def snapshot_dir(data_dir: Path) -> Path:
    return data_dir / "snapshots" / "wikimedia_country_project_page"


def snapshot_path(data_dir: Path, day: date) -> Path:
    return snapshot_dir(data_dir) / f"date={day.isoformat()}.parquet"


def manifest_path(data_dir: Path) -> Path:
    return snapshot_dir(data_dir) / "manifest.jsonl"


def parse_index(html: str) -> set[date]:
    """Дни, файлы которых есть в индексе источника."""
    return {date.fromisoformat(m) for m in _INDEX_RE.findall(html)}


def parse_tsv(content: bytes) -> tuple[pd.DataFrame, int, int]:
    """Файл дня → (строки с QID в колонках KEEP, всего строк, строк без QID).

    QID пустой записан как `""` (две кавычки) — приводится к пустой строке.
    """
    df = pd.read_csv(
        io.BytesIO(content),
        sep="\t",
        header=None,
        names=COLUMNS,
        dtype=str,
        keep_default_na=False,
        quoting=3,
    )
    total = len(df)
    df["qid"] = df["qid"].str.strip('"')
    has_qid = df["qid"].str.match(r"^Q\d+$")
    kept = df[has_qid].copy()
    kept["page_id"] = pd.to_numeric(kept["page_id"], errors="coerce").astype("int64")
    kept["views"] = pd.to_numeric(kept["views"], errors="coerce").astype("int32")
    return kept[KEEP].reset_index(drop=True), total, total - len(kept)


def read_manifest(data_dir: Path) -> dict[str, ManifestRow]:
    """Последняя запись по каждому дню."""
    path = manifest_path(data_dir)
    rows: dict[str, ManifestRow] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = ManifestRow(**json.loads(line))
                rows[row.day] = row
    return rows


class Manifest:
    """Дописываемый построчно журнал загрузки; запись из нескольких потоков под замком."""

    def __init__(self, data_dir: Path) -> None:
        self.path = manifest_path(data_dir)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def add(self, row: ManifestRow) -> None:
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def make_client(user_agent: str) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": user_agent},
        verify=ssl.create_default_context(),
        timeout=httpx.Timeout(180.0, connect=30.0),
        follow_redirects=True,
    )


def fetch_bytes(client: httpx.Client, url: str) -> bytes | None:
    """Содержимое файла; None — файла нет (404). Остальные сбои после повторов — исключение."""
    last: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            resp = client.get(url)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.content
        except (httpx.HTTPError, OSError) as exc:
            last = exc
            log.warning("попытка %d/%d: %s (%s)", attempt, RETRIES, url, exc.__class__.__name__)
            time.sleep(PAUSE_S * attempt)
    raise RuntimeError(f"не удалось получить {url}") from last


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(path)


def ingest_day(client: httpx.Client, data_dir: Path, day: date, in_index: bool) -> ManifestRow:
    """Загрузить один день и вернуть запись для манифеста (файл parquet — побочный эффект)."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    if not in_index:
        return ManifestRow(
            day=day.isoformat(),
            status="missing_remote",
            fetched_at=now,
            detail="дня нет в индексе источника",
        )
    content = fetch_bytes(client, f"{BASE_URL}{day.isoformat()}.tsv")
    if content is None:
        return ManifestRow(
            day=day.isoformat(),
            status="missing_remote",
            fetched_at=now,
            detail="404 при наличии в индексе",
        )
    if not content.strip():
        # Файл в индексе есть, но пустой (08.11.2026: 0 байт). Это отсутствие данных, а не день
        # без просмотров (TM-5): отдельное состояние, повторный запуск перезапросит день.
        return ManifestRow(
            day=day.isoformat(),
            status="empty_remote",
            sha256=hashlib.sha256(content).hexdigest(),
            bytes=len(content),
            fetched_at=now,
            detail="файл в индексе источника пуст",
        )
    df, total, no_qid = parse_tsv(content)
    write_parquet_atomic(df, snapshot_path(data_dir, day))
    return ManifestRow(
        day=day.isoformat(),
        status="ok",
        sha256=hashlib.sha256(content).hexdigest(),
        bytes=len(content),
        rows_total=total,
        rows_no_qid=no_qid,
        rows_kept=len(df),
        countries=int(df["country_code"].nunique()),
        fetched_at=now,
    )


def run(first: date, last: date, workers: int) -> int:
    settings = Settings.load()
    data_dir = settings.data_dir
    # «Готово» — только день с данными: пустой файл источника перезапрашивается (его могут дозалить).
    done = {d for d, r in read_manifest(data_dir).items() if r.status == "ok" and r.rows_total > 0}
    with make_client(settings.user_agent) as client:
        index_html = fetch_bytes(client, BASE_URL)
        if index_html is None:
            raise RuntimeError("индекс источника недоступен")
        available = parse_index(index_html.decode("utf-8", "replace"))
        days = [first + timedelta(n) for n in range((last - first).days + 1)]
        todo = [d for d in days if d.isoformat() not in done]
        log.info(
            "дней в диапазоне %d, уже загружено %d, к загрузке %d",
            len(days),
            len(days) - len(todo),
            len(todo),
        )
        manifest = Manifest(data_dir)
        failed = 0

        def work(day: date) -> None:
            nonlocal failed
            try:
                manifest.add(ingest_day(client, data_dir, day, day in available))
            except Exception as exc:  # noqa: BLE001 — сбой одного дня не должен ронять остальные; он записан
                failed += 1
                manifest.add(
                    ManifestRow(
                        day=day.isoformat(),
                        status="error",
                        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                        detail=f"{exc.__class__.__name__}: {exc}"[:300],
                    )
                )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, _ in enumerate(pool.map(work, todo), 1):
                if n % 25 == 0:
                    log.info("обработано %d из %d", n, len(todo))
    log.info("готово; ошибок: %d (повторный запуск догрузит их)", failed)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Загрузка Wikimedia country_project_page в parquet")
    ap.add_argument("--from", dest="first", type=date.fromisoformat, default=FIRST_DAY)
    ap.add_argument(
        "--to", dest="last", type=date.fromisoformat, default=date.today() - timedelta(days=2)
    )
    ap.add_argument(
        "--workers", type=int, default=3, help="одновременных запросов (по умолчанию 3)"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # по строке на каждый запрос — шум
    return run(args.first, args.last, max(1, min(args.workers, 4)))


if __name__ == "__main__":
    raise SystemExit(main())
