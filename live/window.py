"""Окно данных живого журнала: только дни с 01.06.2026; резерв 01.01–31.05.2026 не читается (0003, §2).

Журналу нужны свежие данные: тишина 180 дней перед событием, окна присутствия, размеры стран. Всё это берётся из
снимков с 01.06.2026, причём производные журнала (покрытие, присутствие, панель, события) строятся заново в
`derived/live/`. Общие файлы `coverage.parquet` и `presence.parquet` не читаются: в них есть и резерв. Дни до
01.06.2026 для журнала **не наблюдались**: окна, которые на них заходят, считаются неполными (TM-5).

@invariant: ни одна функция модуля не читает снимок или производный файл за день раньше 01.06.2026
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from identity import qid as qid_mod
from lock import registry as locks
from measure import presence as pr
from p0002 import bounds as bd

LIVE_DATA_FIRST = date(2026, 6, 1)
RESERVE_FIRST = locks.RESERVE_FIRST  # даты резерва — у реестра замков (TM-2, ревизия Р2)
RESERVE_LAST = locks.RESERVE_LAST


class ReserveError(RuntimeError):
    """Запрос дня из резерва итоговой проверки или раньше окна журнала."""


def check_day(day: date) -> None:
    if RESERVE_FIRST <= day <= RESERVE_LAST:
        raise ReserveError(f"{day}: резерв итоговой проверки 01.01–31.05.2026 не читается")
    if day < LIVE_DATA_FIRST:
        raise ReserveError(f"{day} раньше окна живого журнала ({LIVE_DATA_FIRST})")


def live_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "live"


def panel_path(data_dir: Path, month: str) -> Path:
    return live_dir(data_dir) / "panel" / f"month={month}.parquet"


def months(last: date) -> list[str]:
    return qid_mod.months_between(f"{LIVE_DATA_FIRST:%Y-%m}", f"{last:%Y-%m}")


def ok_days(data_dir: Path, last: date) -> list[date]:
    """Загруженные дни окна журнала (статус ok), по порядку."""
    out = []
    for d, row in wm.read_manifest(data_dir).items():
        day = date.fromisoformat(d)
        if row.status == "ok" and LIVE_DATA_FIRST <= day <= last:
            out.append(day)
    return sorted(out)


def day_coverage(data_dir: Path, day: date) -> pd.DataFrame:
    """Покрытие одного дня по странам протокола: строк и минимум просмотров."""
    check_day(day)
    df = pd.read_parquet(wm.snapshot_path(data_dir, day), columns=["country_code", "views"])
    df = df[df["country_code"].isin(bd.COUNTRIES)]
    agg = df.groupby("country_code")["views"].agg(rows="count", min_views="min").reset_index()
    agg.insert(0, "day", pd.Timestamp(day))
    return agg


def coverage(data_dir: Path, last: date) -> pd.DataFrame:
    """Покрытие окна журнала; посчитанные дни берутся из `derived/live/coverage.parquet`, новые дописываются."""
    path = live_dir(data_dir) / "coverage.parquet"
    have = (
        pd.read_parquet(path)
        if path.is_file()
        else pd.DataFrame(columns=["day", "country_code", "rows", "min_views"])
    )
    known = {d.date() for d in pd.to_datetime(have["day"])}
    new = [day_coverage(data_dir, d) for d in ok_days(data_dir, last) if d not in known]
    if new:
        have = pd.concat([have, *new], ignore_index=True).sort_values(
            ["day", "country_code"], ignore_index=True
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        qid_mod.write_atomic(have, path)
    have["day"] = pd.to_datetime(have["day"]).astype("datetime64[ns]")
    return have[have["day"] <= pd.Timestamp(last)].reset_index(drop=True)


def presence(data_dir: Path, cov: pd.DataFrame, last: date) -> pd.DataFrame:
    """Присутствие стран (день × страна) с 01.06.2026 по `last` — правила 0001/0002 (`PresenceRules`)."""
    days = set(ok_days(data_dir, last))
    wide = pr.presence_by_day(cov, days, LIVE_DATA_FIRST, last)
    wide.index = pd.DatetimeIndex(wide.index).astype("datetime64[ns]")
    return wide.reindex(columns=list(bd.COUNTRIES), fill_value=False)


def build_panel_month(data_dir: Path, month: str) -> int:
    """Панель месяца журнала из снимков (тот же код, что в 0001: сумма по разделам, сверка)."""
    check_day(date.fromisoformat(month + "-01"))
    rows = qid_mod.load_month(data_dir, month, bd.COUNTRIES)
    if rows.empty:
        return 0
    panel = qid_mod.build_panel(rows)
    problems = qid_mod.verify(rows, panel)
    if problems:
        raise RuntimeError(f"панель {month} не сошлась со снимками: {problems[:3]}")
    qid_mod.write_atomic(panel, panel_path(data_dir, month))
    return len(panel)


def load_panel(data_dir: Path, start: date, end: date) -> pd.DataFrame:
    """Строки панели журнала за [max(start, 01.06.2026), end]: `day, country_code, qid (int), views`."""
    start = max(start, LIVE_DATA_FIRST)
    check_day(start)
    frames = []
    cur = date(start.year, start.month, 1)
    while cur <= end:
        path = panel_path(data_dir, f"{cur:%Y-%m}")
        if path.is_file():
            df = pd.read_parquet(path, columns=["day", "country_code", "qid", "views"],
                                 filters=[("day", ">=", pd.Timestamp(start)), ("day", "<=", pd.Timestamp(end))])  # fmt: skip
            frames.append(df)
        cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    if not frames:
        return pd.DataFrame(columns=["day", "country_code", "qid", "views"])
    rows = pd.concat(frames, ignore_index=True)
    rows["day"] = rows["day"].astype("datetime64[ns]")
    rows["qid"] = rows["qid"].str.slice(1).astype("int64")
    rows["views"] = rows["views"].astype("int64")
    return rows


def panel_lookup(data_dir: Path):
    """Просмотры и число разделов по ключам (qid — целое, страна, день) из панели журнала."""

    def lookup(keys: pd.DataFrame) -> pd.DataFrame:
        frames = []
        keys = keys[keys["day"] >= pd.Timestamp(LIVE_DATA_FIRST)]
        for month, part in keys.groupby(keys["day"].dt.strftime("%Y-%m")):
            path = panel_path(data_dir, str(month))
            if not path.is_file():
                continue
            panel = pd.read_parquet(
                path, columns=["day", "country_code", "qid", "views", "n_projects"]
            )
            panel["day"] = panel["day"].astype("datetime64[ns]")
            panel["qid"] = panel["qid"].str.slice(1).astype("int64")
            part = part.assign(day=part["day"].astype("datetime64[ns]"))
            frames.append(part.merge(panel, on=["qid", "country_code", "day"], how="inner"))
        cols = ["qid", "country_code", "day", "views", "n_projects"]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)

    return lookup
