"""Тождество по QID: панель «день × страна × явление» из дневных снимков Wikimedia (PIPELINE, шаг 2).

    python -m identity.qid --from 2023-02 --to 2025-07 --countries NL,BE,DE,GB,US,FR,PL,UA

В протоколе 0001 тождество — **только ключ Wikidata (QID)**: статья en.wikipedia, nl.wikipedia и
de.wikipedia об одном и том же имеет один QID, поэтому «одно явление на разных языках» решается
без модели (TM-3: модель не участвует). Строки без QID к этому моменту уже отброшены загрузчиком
и посчитаны в манифесте.

Одно явление в стране встречается в нескольких строках — по одной на языковой раздел, где оно
прошло порог публикации. Просмотры явления = **сумма по этим разделам** (нижняя граница истинных,
ревью §4.2); `n_projects` — в скольких разделах оно опубликовано, `n_rows` — сколько строк слито
(строка может повторяться и внутри раздела, если у QID несколько страниц).

Результат — `TM_DATA_DIR/derived/panel/month=YYYY-MM.parquet`: `day, country_code, qid, views,
n_projects, n_rows`. Месяц целиком помещается в память (США — до 145 тыс. строк в день). Каждый
месяц сверяется со снимками: число слитых строк и сумма просмотров по стране и дню совпадают.
Файл пересобирается одной командой, руками не правится.

@invariant: снимки только читаются; панель пишется атомарно (временный файл → rename)
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings

QID_RE = r"^Q\d+$"
PROTOCOL_COUNTRIES = ("NL", "BE", "DE", "GB", "US", "FR", "PL", "UA")


def panel_path(data_dir: Path, month: str) -> Path:
    return data_dir / "derived" / "panel" / f"month={month}.parquet"


def month_days(month: str) -> list[date]:
    first = date.fromisoformat(month + "-01")
    nxt = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
    return [first + timedelta(n) for n in range((nxt - first).days)]


def load_month(data_dir: Path, month: str, countries: tuple[str, ...]) -> pd.DataFrame:
    """Строки снимков месяца по выбранным странам; в колонке `day` — дата снимка."""
    ok = {d for d, r in wm.read_manifest(data_dir).items() if r.status == "ok"}
    frames = []
    for day in month_days(month):
        if day.isoformat() not in ok:
            continue
        df = pd.read_parquet(
            wm.snapshot_path(data_dir, day), columns=["country_code", "project", "qid", "views"]
        )
        df = df[df["country_code"].isin(countries)].copy()
        df.insert(0, "day", pd.Timestamp(day))
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["day", "country_code", "project", "qid", "views"])
    return pd.concat(frames, ignore_index=True)


def build_panel(rows: pd.DataFrame) -> pd.DataFrame:
    """Строки снимков → панель: просмотры суммируются по разделам."""
    g = rows.assign(views=rows["views"].astype("int64")).groupby(
        ["day", "country_code", "qid"], sort=True
    )
    return g.agg(
        views=("views", "sum"), n_projects=("project", "nunique"), n_rows=("views", "size")
    ).reset_index()


def verify(rows: pd.DataFrame, panel: pd.DataFrame) -> list[str]:
    """Сверка панели со строками, из которых она собрана; пустой список — всё сошлось."""
    problems = []
    if not panel["qid"].str.match(QID_RE).all():
        problems.append("в панели есть QID не вида Q<число>")
    if int(panel["n_rows"].sum()) != len(rows):
        problems.append(f"слито строк {int(panel['n_rows'].sum())}, в снимках {len(rows)}")
    src = rows.assign(views=rows["views"].astype("int64"))
    by_src = src.groupby(["day", "country_code"])["views"].sum()
    by_pan = panel.groupby(["day", "country_code"])["views"].sum()
    aligned = by_pan.reindex(by_src.index)
    if len(by_src) != len(by_pan) or aligned.isna().any() or (by_src - aligned).abs().sum() != 0:
        problems.append("сумма просмотров по стране и дню не совпала со снимками")
    if panel.duplicated(["day", "country_code", "qid"]).any():
        problems.append("дубли (день, страна, QID)")
    return problems


def write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    df.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(path)


def build_month(data_dir: Path, month: str, countries: tuple[str, ...]) -> tuple[int, list[str]]:
    """Собрать, сверить и записать месяц. Возвращает (строк панели, замечания сверки)."""
    rows = load_month(data_dir, month, countries)
    if rows.empty:
        return 0, []
    panel = build_panel(rows)
    problems = verify(rows, panel)
    if not problems:
        write_atomic(panel, panel_path(data_dir, month))
    return len(panel), problems


def months_between(first: str, last: str) -> list[str]:
    y, m = map(int, first.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Панель день × страна × QID из снимков Wikimedia")
    ap.add_argument("--from", dest="first", default="2023-02")
    ap.add_argument("--to", dest="last", default="2025-07")
    ap.add_argument("--countries", default=",".join(PROTOCOL_COUNTRIES))
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    countries = tuple(args.countries.split(","))
    bad = 0
    for month in months_between(args.first, args.last):
        n, problems = build_month(data_dir, month, countries)
        status = "ПРОБЛЕМЫ: " + "; ".join(problems) if problems else "сверено"
        bad += bool(problems)
        sys.stdout.write(f"{month}: строк панели {n}, {status}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
