"""Архив Google Trending Now (GoogleTrendArchive): загрузка закреплённой версии и сверка (концепция §11.1; этап 1).

    python -m collect.google_trend_archive --download     # файл версии 13.01.2026 → snapshots/google_trend_archive/raw
    python -m collect.google_trend_archive --load         # CSV → snapshots/google_trend_archive/trends.parquet

Источник — Urman, Hannák, Baumann, ICWSM 2026; Hugging Face `aurman/GoogleTrendArchive`, CC-BY-4.0, DOI
10.57967/hf/7531. Берётся **исходный файл статьи** в версии `38674a1` (13.01.2026): 28.11.2024 – 03.01.2026. Более
поздние версии архива (до 17.05.2026 и до 13.11.2026) содержат дни резерва 01.01–31.05.2026 и не загружаются;
дни 01–03.01.2026 исходного файла отсекаются замком `reserve-2026` при разборе (`lock.registry`, источник
`google_trend_archive`). Разрешение владельца на загрузку — 10.12.2026.

Загрузка идёт во временный файл и переименовывается только после сверки размера и SHA-256 с хранилищем
(TM-12: файл тот, что опубликован, а не «похожий»).

**Разбор** (`--load`): CSV читается кусками; строка, у которой хоть одна дата — старт, конец, дни сбора —
попадает в резерв (границы берутся из замка `reserve-2026`), отбрасывается до любого разбора содержания и
только считается. Остальные строки переносятся как есть, с разобранными датами.

@invariant: файл не правится; в каталог попадает только файл с совпавшей суммой; строки с днями резерва
в parquet не попадают
"""

from __future__ import annotations

import argparse
import hashlib
import ssl
import sys
from pathlib import Path

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from collect.config import read_env
from lock import registry as locks

REPO = "aurman/GoogleTrendArchive"
REVISION = "38674a1c7d3bb4ec68cbddbec06f99814d9c7ef8"
FILE = "googletrendarchive_preprocessed.csv"
SIZE = 1_471_975_779
SHA256 = "d1d3a0e93afb5fe9e7a903a6dce1f7760387c10cf17a49a02ec9a46ec8909698"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILE}"
CHUNK = 1 << 20
#: Колонки с датами: любая из них в резерве — строка отбрасывается.
DATE_COLUMNS = (
    "start_time",
    "end_time",
    "first_collection_date",
    "last_collection_date",
    "collection_date",
)
ROWS_PER_CHUNK = 500_000


def raw_dir(data_dir: Path) -> Path:
    return data_dir / "snapshots" / "google_trend_archive" / "raw"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path: Path) -> bool:
    return path.is_file() and path.stat().st_size == SIZE and sha256_of(path) == SHA256


def download(data_dir: Path) -> Path:
    """Скачать закреплённую версию; вернуть путь к сверенному файлу."""
    target = raw_dir(data_dir) / FILE
    if verified(target):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    headers = {"User-Agent": "research-client/1.0"}
    with (
        httpx.Client(
            verify=ssl.create_default_context(), timeout=120, follow_redirects=True, headers=headers
        ) as client,
        client.stream("GET", URL) as resp,
    ):
        resp.raise_for_status()
        with part.open("wb") as fh:
            for block in resp.iter_bytes(CHUNK):
                fh.write(block)
    if part.stat().st_size != SIZE or sha256_of(part) != SHA256:
        raise RuntimeError(f"{part}: размер или SHA-256 не совпали с хранилищем — файл не принят")
    part.replace(target)
    return target


def parquet_path(data_dir: Path) -> Path:
    return data_dir / "snapshots" / "google_trend_archive" / "trends.parquet"


# rule:TM-8 — архив — один файл со всеми датами: день проверить до чтения нельзя, строки резерва отбрасываются
# по границам замка `reserve-2026` сразу после разбора дат, до любого разбора содержания
def drop_reserve(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Разобрать даты и отбросить строки, задевающие резерв; (оставшиеся строки, число отброшенных)."""
    reserve = locks.get("reserve-2026")
    first, last = pd.Timestamp(reserve.first), pd.Timestamp(reserve.last) + pd.Timedelta(days=1)
    hit = pd.Series(False, index=frame.index)
    for column in DATE_COLUMNS:
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
        hit |= (frame[column] >= first) & (frame[column] < last)
    return frame[~hit].reset_index(drop=True), int(hit.sum())


def load(data_dir: Path) -> tuple[int, int]:
    """CSV закреплённой версии → parquet без дней резерва; (строк записано, строк отброшено)."""
    source = raw_dir(data_dir) / FILE
    if not verified(source):
        raise RuntimeError(f"{source}: нет сверенного файла — сначала --download")
    target = parquet_path(data_dir)
    tmp = target.with_suffix(".parquet.tmp")
    kept = dropped = 0
    writer = None
    try:
        for chunk in pd.read_csv(source, chunksize=ROWS_PER_CHUNK, dtype=str, keep_default_na=False,
                                 na_values=["NA"]):  # fmt: skip
            chunk, n_drop = drop_reserve(chunk)
            dropped += n_drop
            kept += len(chunk)
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table.cast(writer.schema))
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(target)
    return kept, dropped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Архив Google Trending Now: загрузка закреплённой версии"
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true")
    group.add_argument("--load", action="store_true")
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    if args.download:
        path = download(data_dir)
        sys.stdout.write(f"{path}: сверен ({SIZE} байт, SHA-256 {SHA256[:12]}…)\n")
    else:
        kept, dropped = load(data_dir)
        sys.stdout.write(
            f"{parquet_path(data_dir)}: строк {kept}; отброшено с днями резерва {dropped}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
