"""Границы данных протокола 0002 и чтение данных только до границы этапа (протокол 0002, §4, §15).

До открытия отложенного периода код видит данные **не позже 30.06.2025**, после открытия — не позже
31.12.2025; **2026 год не читается ни в каком режиме** (резерв для итоговой проверки). Этап определяется
замком (`p0002.lock`): нет замка — обучение.

Граница — не фильтр после чтения, а условие самого чтения: parquet читается с фильтром по дню, файлы
месяцев после границы не открываются. Исход, признак или испытание коридора видны, только если событие
подтверждено не позже границы (§15.1): строки после границы просто не загружаются, и подтверждение
1–2 дня спустя для последних дней этапа не наступает.

Панель: месяцы до 06.2025 — общие с 0001 (`derived/panel`, тот же расчёт по тем же снимкам); месяцы 07–12.2025 —
только `derived/p0002/panel`, они строятся при открытии периода. Файл панели 0001 за 07.2025 не читается (§15.4).

@invariant: ни одна функция модуля не возвращает строк с днём позже границы и строк 2026 года
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from collect import coverage as cv
from identity import qid as qid_mod
from lock import registry as locks
from measure import events as ev
from p0002 import lock

DATA_FIRST = date(2023, 2, 6)
TRAIN_CUTOFF = date(2025, 6, 30)
DATA_CUTOFF = date(2025, 12, 31)
RESERVE_FIRST = locks.RESERVE_FIRST  # даты резерва — у реестра замков (TM-2, ревизия Р2)

#: Даты t0 (§15.1): окно цели 14 дней + 2 дня подтверждения не выходят за границу этапа.
TRAIN_T0_LAST = date(2025, 6, 14)
HOLDOUT_T0_FIRST = date(2025, 7, 1)
HOLDOUT_T0_LAST = date(2025, 12, 15)
#: Последние 180 дней обучения: перекалибровка, базовые уровни 1, 2, 4.
RECENT_FIRST = date(2024, 12, 17)
#: Отладка внутри обучения: подгонка / проверка.
DEV_FIT_LAST = date(2024, 12, 14)
DEV_VALID_FIRST = date(2025, 1, 1)

#: Новое явление: 180 дней тишины во всех семи странах, допуск 7 дней отсутствия страны (§3, §15.2).
SILENCE_DAYS = 180
SILENCE_MAX_MISSING = 7

COUNTRIES = ev.PROTOCOL_COUNTRIES
KEYS = ("90", "200", "500", "rel90")
#: Последний месяц, общий с панелью 0001.
SHARED_PANEL_LAST = "2025-06"


class DataBoundaryError(RuntimeError):
    """Запрос данных за границей этапа или из резерва 2026 года."""


def cutoff(data_dir: Path) -> date:
    """Граница данных текущего этапа: 30.06.2025 до открытия, 31.12.2025 после."""
    return DATA_CUTOFF if lock.is_open(data_dir) else TRAIN_CUTOFF


def check_day(day: date, limit: date) -> None:
    """Отказ, если день в резерве 2026 года или позже границы этапа."""
    if day >= RESERVE_FIRST:
        raise DataBoundaryError(f"{day}: 2026 год — резерв итоговой проверки, не читается")
    if day > limit:
        raise DataBoundaryError(f"{day} позже границы этапа {limit}")


def derived_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "p0002"


def panel_path(data_dir: Path, month: str) -> Path:
    """Файл панели месяца для 0002: до 06.2025 — общий с 0001, дальше — свой."""
    if month <= SHARED_PANEL_LAST:
        return qid_mod.panel_path(data_dir, month)
    return derived_dir(data_dir) / "panel" / f"month={month}.parquet"


def _day_filter(limit: date) -> list[tuple]:
    return [("day", "<=", pd.Timestamp(limit))]


def read_presence(
    data_dir: Path, limit: date, countries: tuple[str, ...] = COUNTRIES
) -> pd.DataFrame:
    """Присутствие страны по дням до границы: матрица день × страна (bool)."""
    check_day(limit, limit)
    table = pd.read_parquet(data_dir / "derived" / "presence.parquet", filters=_day_filter(limit))
    table = table[table["country_code"].isin(countries)]
    wide = table.pivot(index="day", columns="country_code", values="present").astype(bool)
    wide.index = pd.DatetimeIndex(wide.index).astype("datetime64[ns]")
    return wide.reindex(columns=list(countries), fill_value=False)


def read_coverage(
    data_dir: Path, limit: date, countries: tuple[str, ...] = COUNTRIES
) -> pd.DataFrame:
    """Покрытие снимков (день, страна, строк) до границы."""
    check_day(limit, limit)
    table = pd.read_parquet(
        cv.coverage_path(data_dir),
        columns=["day", "country_code", "rows"],
        filters=_day_filter(limit),
    )
    table = table[table["country_code"].isin(countries)].copy()
    table["day"] = table["day"].astype("datetime64[ns]")
    return table.reset_index(drop=True)


def load_panel(
    data_dir: Path, start: date, end: date, limit: date, countries: tuple[str, ...] = COUNTRIES
) -> pd.DataFrame:
    """Строки панели за [start, min(end, limit)]: `day, country_code, qid (int), views`.

    `end` позже границы **обрезается** (так окна подтверждения последних дней этапа просто не видят
    будущего); `start` позже границы — ошибка вызывающего.
    """
    check_day(limit, limit)
    check_day(start, limit)
    end = min(end, limit)
    frames = []
    cur = date(start.year, start.month, 1)
    while cur <= end:
        path = panel_path(data_dir, f"{cur.year:04d}-{cur.month:02d}")
        if path.is_file():
            df = pd.read_parquet(
                path,
                columns=["day", "country_code", "qid", "views"],
                filters=[("country_code", "in", list(countries)), *_day_filter(end)],
            )
            frames.append(df[df["day"] >= pd.Timestamp(start)])
        cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    if not frames:
        return pd.DataFrame(columns=["day", "country_code", "qid", "views"])
    rows = pd.concat(frames, ignore_index=True)
    rows["day"] = rows["day"].astype("datetime64[ns]")
    rows["qid"] = rows["qid"].str.slice(1).astype("int64")
    rows["views"] = rows["views"].astype("int64")
    return rows


def months(first: str, limit: date) -> list[str]:
    """Месяцы от `first` до месяца границы включительно."""
    return qid_mod.months_between(first, f"{limit.year:04d}-{limit.month:02d}")
