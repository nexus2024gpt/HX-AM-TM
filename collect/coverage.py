"""Покрытие загруженных данных: по каждой стране и дню — сколько строк и какой минимум просмотров.

    python -m collect.coverage                       # пересобрать coverage.parquet и показать страны протокола
    python -m collect.coverage --countries NL,BE,UA  # другие страны

Зачем. Протокол 0001 предполагает, что восемь стран наблюдаются весь период с порогом 90. Источник
этого не обещает: порог зависит от риска страны (90 / 550 / 1000), США до 20.09.2023 опубликованы
другим малым набором, часть стран появилась только 15.02.2024, а Нидерландов в последние годы нет
вовсе. Эта таблица превращает «кажется» в измеренное: страна «присутствует» в день, если в нём
не меньше `PRESENT_MIN_ROWS` строк (единичные строки — шум приватности, не публикация).

Результат — `TM_DATA_DIR/snapshots/wikimedia_country_project_page/coverage.parquet`
(день, страна, строк, минимум и медиана просмотров). Читает только parquet-снимки. Дни под закрытым замком
(резерв 01.01–31.05.2026) не читаются и в свод не входят — для свода они «не наблюдались», а не «нет страны»
(TM-5, TM-8; ревизия правил 11.12.2026, Р3: до неё резерв в свод попадал).

@invariant: снимки не меняются; пишется один производный файл coverage.parquet
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from lock import registry as locks

#: Меньше строк в день — считаем, что страна не опубликована (единичные строки — шум приватности).
PRESENT_MIN_ROWS = 100

PROTOCOL_COUNTRIES = ("NL", "BE", "DE", "GB", "US", "FR", "PL", "UA")


def coverage_path(data_dir: Path) -> Path:
    return wm.snapshot_dir(data_dir) / "coverage.parquet"


def build(data_dir: Path) -> pd.DataFrame:
    """Свод по всем загруженным дням: (день, страна) → строк, минимум и медиана просмотров."""
    frames = []
    for day, row in sorted(wm.read_manifest(data_dir).items()):
        if row.status != "ok":
            continue
        try:
            locks.check_read(data_dir, locks.SOURCE_A, date.fromisoformat(day))
        except locks.LockedData:
            continue
        df = pd.read_parquet(
            wm.snapshot_path(data_dir, date.fromisoformat(day)), columns=["country_code", "views"]
        )
        agg = df.groupby("country_code")["views"].agg(
            rows="count", min_views="min", median_views="median"
        )
        agg.insert(0, "day", pd.Timestamp(day))
        frames.append(agg.reset_index())
    out = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["country_code", "day", "rows", "min_views", "median_views"])
    )
    out.to_parquet(coverage_path(data_dir), compression="zstd", index=False)
    return out


def longest_gap(days: list[date], present: set[date]) -> tuple[int, date | None]:
    """Самый длинный непрерывный отрезок дней без страны: (длина, первый день отрезка)."""
    best, best_start, run, start = 0, None, 0, None
    for d in days:
        if d in present:
            run, start = 0, None
        else:
            run += 1
            start = start or d
            if run > best:
                best, best_start = run, start
    return best, best_start


def summarize(
    cov: pd.DataFrame, manifest: dict[str, wm.ManifestRow], countries: tuple[str, ...]
) -> pd.DataFrame:
    """По стране: когда впервые и в последний раз присутствует, доля дней, главный пропуск, пороги."""
    ok_days = sorted(date.fromisoformat(d) for d, r in manifest.items() if r.status == "ok")
    rows = []
    for cc in countries:
        c = cov[(cov["country_code"] == cc) & (cov["rows"] >= PRESENT_MIN_ROWS)]
        present = {d.date() for d in c["day"]}
        gap, gap_start = longest_gap(ok_days, present)
        rows.append(
            {
                "страна": cc,
                "первый_день": min(present) if present else None,
                "последний_день": max(present) if present else None,
                "дней_присутствует": len(present),
                "доля_дней": round(len(present) / len(ok_days), 3) if ok_days else 0.0,
                "макс_пропуск_дней": gap,
                "пропуск_с": gap_start,
                "мин_просмотров_мин": int(c["min_views"].min()) if len(c) else None,
                "мин_просмотров_макс": int(c["min_views"].max()) if len(c) else None,
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Покрытие стран в загруженных данных Wikimedia")
    ap.add_argument("--countries", default=",".join(PROTOCOL_COUNTRIES))
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    manifest = wm.read_manifest(data_dir)
    cov = build(data_dir)
    ok = sum(1 for r in manifest.values() if r.status == "ok")
    missing = sorted(d for d, r in manifest.items() if r.status == "missing_remote")
    sys.stdout.write(f"дней загружено: {ok}; нет в источнике: {len(missing)} {missing[:10]}\n")
    table = summarize(cov, manifest, tuple(args.countries.split(",")))
    sys.stdout.write(table.to_string(index=False) + "\n")
    first = date(2023, 2, 6)
    sys.stdout.write(
        f"(диапазон {first} … {first + timedelta(days=max(ok, 1) - 1)}, присутствие = ≥{PRESENT_MIN_ROWS} строк в день)\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
