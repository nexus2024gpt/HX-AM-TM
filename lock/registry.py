"""Реестр замков на данные и проверка чтения: просмотры закрытых дней не читаются до открытия (TM-8).

    python -m lock.registry          # замки и их состояние на этой машине

Замок — источник, диапазон дат и условие открытия:
  - `protocol` — открывается один раз, когда владелец принял протокол проверки: `open_lock` атомарно
    создаёт файл `runs/LOCK_OPENED_<имя>` с протоколом, словами владельца и коммитом; второе открытие —
    отказ (образец — `p0002/lock.py`, замок отложенного периода 0002);
  - `never` — не открывается вообще: резерв итоговой проверки 01.01–31.05.2026 (решение владельца
    08.12.2026).

Слово — «замок» (решение владельца 11.12.2026, ревизия правил Р1; до того в коде — «печать»).

Код, читающий **просмотры** источника за день или диапазон, сначала зовёт `check_read` или `check_range`.
Сборщики и сопоставление названий с QID (ступень «сбор») замком не останавливаются: они пишут файлы и
читают названия, а не просмотры. Что из закрытого уже прочитано, записано в самом замке (`touched`).

Даты резерва — **только здесь** (`RESERVE_FIRST`, `RESERVE_LAST`); остальной код берёт их отсюда (TM-2,
ревизия правил Р2).

Замок — файл на машине владельца, а не криптография: держит ошибку кода, а не намерение.

@invariant: код не удаляет и не перезаписывает файл открытия; замок `never` не открывается
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

PROTOCOL, NEVER = "protocol", "never"

#: Имена источников — имена каталогов снимков в `TM_DATA_DIR/snapshots/`.
SOURCE_A = "wikimedia_country_project_page"
SOURCE_B = "wikimedia_top_per_country"
SOURCE_C = "wikimedia_top_per_project"
#: Архив Google Trending Now (Urman, Hannák, Baumann; Hugging Face aurman/GoogleTrendArchive). Версии после
#: 13.01.2026 содержат дни резерва — замок держит их и при чтении исходного файла (его 01–03.01.2026).
SOURCE_GTA = "google_trend_archive"

#: Резерв итоговой проверки (решение владельца 08.12.2026). Единственный владелец этих дат.
RESERVE_FIRST = date(2026, 1, 1)
RESERVE_LAST = date(2026, 5, 31)


def in_reserve(day: date) -> bool:
    return RESERVE_FIRST <= day <= RESERVE_LAST


@dataclass(frozen=True)
class Lock:
    name: str
    sources: frozenset[str]
    first: date
    last: date
    opens_by: str
    reason: str
    #: Что из закрытого уже читалось и чем — честная запись, а не разрешение.
    touched: str = ""

    def covers(self, source: str, day: date) -> bool:
        return source in self.sources and self.first <= day <= self.last


LOCKS: tuple[Lock, ...] = (
    Lock(
        name="bc-2021-2022",
        sources=frozenset({SOURCE_B, SOURCE_C}),
        first=date(2021, 1, 1),
        last=date(2022, 12, 31),
        opens_by=PROTOCOL,
        reason="подтверждение уровня 1 назад во времени: К13 и КМ2 (ADR-0007 §4) — другой источник, "
        "другие годы",
        # Сопоставление названий с QID до открытия допустимо (решение владельца 11.12.2026, ревизия Р7).
        touched="названия статей (сопоставление с QID) и число строк по дням; просмотры не читались "
        "(10.12.2026)",
    ),
    Lock(
        name="bc-2026-06",
        sources=frozenset({SOURCE_B, SOURCE_C}),
        first=date(2026, 6, 1),
        # Граница открыта: набор растёт с каждым днём публикации; конец назовёт протокол, до него под замком
        # и все будущие дни (решение владельца 11.12.2026: «Резервируй оба набора под верификацию»).
        last=date.max,
        opens_by=PROTOCOL,
        reason="подтверждение уровня 1 вперёд во времени (решение владельца 11.12.2026; ADR-0007 §4, "
        "уточнение) — другой источник, данные новее обучения",
        touched="не собиралось; замер наличия 11.12.2026 — число статей в ответе B за 01.06, 08.12 и "
        "10.12.2026 (DE, US); названия и просмотры не читались",
    ),
    Lock(
        name="reserve-2026",
        sources=frozenset({SOURCE_A, SOURCE_B, SOURCE_C, SOURCE_GTA}),
        first=RESERVE_FIRST,
        last=RESERVE_LAST,
        opens_by=NEVER,
        reason="резерв итоговой проверки, не читается никогда (решение владельца 08.12.2026)",
        touched="A: 151 день резерва скачан 08.12.2026 09:04–09:14, до решения о резерве (коммит "
        "08.12.2026 14:54); `collect.coverage` тогда же посчитал по ним число строк, минимум и медиану "
        "просмотров страны за день (`coverage.parquet`, `derived/presence.parquet`); явления резерва не "
        "анализировались; с 11.12.2026 покрытие дни резерва пропускает. google_trend_archive: у 74 440 "
        "строк исходного файла разобраны только даты — строки отброшены при чтении (10.12.2026)",
    ),
)


class LockedData(RuntimeError):
    """Чтение закрытых данных: замок не открыт или не открывается вообще."""


class LockAlreadyOpened(RuntimeError):
    """Замок уже открыт: второе открытие — только новой редакцией протокола."""


def get(name: str) -> Lock:
    for lock in LOCKS:
        if lock.name == name:
            return lock
    raise KeyError(f"замка «{name}» нет в реестре")


def opened_path(data_dir: Path, lock: Lock) -> Path:
    return data_dir / "runs" / f"LOCK_OPENED_{lock.name}"


def is_open(data_dir: Path, lock: Lock) -> bool:
    return lock.opens_by == PROTOCOL and opened_path(data_dir, lock).exists()


def check_range(data_dir: Path, source: str, first: date, last: date) -> None:
    """Отказ, если диапазон задевает закрытый замок этого источника."""
    for lock in LOCKS:
        if source not in lock.sources or last < lock.first or first > lock.last:
            continue
        if lock.opens_by == NEVER:
            raise LockedData(f"{source} {first}…{last}: замок «{lock.name}» — {lock.reason}")
        if not is_open(data_dir, lock):
            raise LockedData(
                f"{source} {first}…{last}: замок «{lock.name}» не открыт — {lock.reason}. "
                "Открывает принятый владельцем протокол (lock.registry.open_lock)"
            )


def check_read(data_dir: Path, source: str, day: date) -> None:
    """Отказ, если день источника под закрытым замком."""
    check_range(data_dir, source, day, day)


def open_lock(data_dir: Path, name: str, record: dict) -> dict:
    """Открыть замок по принятому протоколу: атомарно создать файл открытия. Второй раз — отказ.

    `record` обязан назвать протокол (`protocol`), слова владельца с датой (`accepted`) и коммит
    (`commit`): открытие без принятого протокола — то, от чего замок и стоит.
    """
    lock = get(name)
    if lock.opens_by == NEVER:
        raise LockedData(f"замок «{name}» не открывается: {lock.reason}")
    missing = [k for k in ("protocol", "accepted", "commit") if not str(record.get(k, "")).strip()]
    if missing:
        raise ValueError(f"открытие замка без {', '.join(missing)}: нужен принятый протокол")
    path = opened_path(data_dir, lock)
    path.parent.mkdir(parents=True, exist_ok=True)
    full = {**record, "lock": name, "opened": datetime.now(UTC).isoformat(timespec="seconds")}
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(full, ensure_ascii=False, indent=2) + "\n")
    except FileExistsError as exc:
        raise LockAlreadyOpened(f"замок «{name}» уже открыт ({path})") from exc
    return full


def main() -> int:
    from collect.config import read_env

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    for lock in LOCKS:
        state = (
            "не открывается"
            if lock.opens_by == NEVER
            else ("ОТКРЫТ" if is_open(data_dir, lock) else "закрыт")
        )
        sources = ", ".join(sorted(lock.sources))
        sys.stdout.write(f"{lock.name}: {sources} {lock.first}…{lock.last} — {state}\n")
        sys.stdout.write(f"  {lock.reason}\n")
        if lock.touched:
            sys.stdout.write(f"  уже читалось: {lock.touched}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
