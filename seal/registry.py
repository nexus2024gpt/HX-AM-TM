"""Реестр печатей и проверка чтения: просмотры запечатанных дней не читаются до открытия (TM-8).

    python -m seal.registry          # печати и их состояние на этой машине

Печать — источник, диапазон дат и условие открытия:
  - `protocol` — открывается один раз, когда владелец принял протокол проверки: `open_seal` атомарно
    создаёт файл `runs/SEAL_OPENED_<имя>` с протоколом, словами владельца и коммитом; второе открытие —
    отказ (образец — `p0002/lock.py`);
  - `never` — не открывается вообще: резерв итоговой проверки 01.01–31.05.2026 (решение владельца
    08.12.2026).

Код анализа, читающий **просмотры** источника за день или диапазон, сначала зовёт `check_read` или
`check_range`. Сборщики и сопоставление названий с QID (ступень «сбор») печатью не останавливаются: они
пишут файлы и читают названия, а не просмотры. Что из запечатанного уже прочитано, записано в самой
печати (`touched`).

Печать — файл на машине владельца, а не криптография: держит ошибку кода, а не намерение.

@invariant: код не удаляет и не перезаписывает файл открытия; печать `never` не открывается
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
#: 13.01.2026 содержат дни резерва — печать держит их и при чтении исходного файла (его 01–03.01.2026).
SOURCE_GTA = "google_trend_archive"


@dataclass(frozen=True)
class Seal:
    name: str
    sources: frozenset[str]
    first: date
    last: date
    opens_by: str
    reason: str
    #: Что из запечатанного уже читалось и чем — честная запись, а не разрешение.
    touched: str = ""

    def covers(self, source: str, day: date) -> bool:
        return source in self.sources and self.first <= day <= self.last


SEALS: tuple[Seal, ...] = (
    Seal(
        name="bc-2021-2022",
        sources=frozenset({SOURCE_B, SOURCE_C}),
        first=date(2021, 1, 1),
        last=date(2022, 12, 31),
        opens_by=PROTOCOL,
        reason="подтверждение уровня 1: К13 и КМ2 (ADR-0007 §4) — другой источник, другие годы",
        touched="названия статей (сопоставление с QID) и число строк по дням; просмотры не читались "
        "(10.12.2026)",
    ),
    Seal(
        name="bc-2026-06",
        sources=frozenset({SOURCE_B, SOURCE_C}),
        first=date(2026, 6, 1),
        # Граница открыта: набор растёт с каждым днём публикации; конец назовёт протокол, до него под печатью
        # и все будущие дни (решение владельца 11.12.2026: «Резервируй оба набора под верификацию»).
        last=date.max,
        opens_by=PROTOCOL,
        reason="подтверждение уровня 1 вперёд во времени (решение владельца 11.12.2026; ADR-0007 §4, "
        "уточнение) — другой источник, данные новее обучения",
        touched="не собиралось; замер наличия 11.12.2026 — число статей в ответе B за 01.06, 08.12 и "
        "10.12.2026 (DE, US); названия и просмотры не читались",
    ),
    Seal(
        name="reserve-2026",
        sources=frozenset({SOURCE_A, SOURCE_B, SOURCE_C, SOURCE_GTA}),
        first=date(2026, 1, 1),
        last=date(2026, 5, 31),
        opens_by=NEVER,
        reason="резерв итоговой проверки, не читается никогда (решение владельца 08.12.2026)",
        touched="google_trend_archive: у 74 440 строк исходного файла разобраны только даты — строки отброшены при чтении, содержание не читалось (10.12.2026)",
    ),
)


class SealedData(RuntimeError):
    """Чтение запечатанных данных: печать не открыта или не открывается вообще."""


class SealAlreadyOpened(RuntimeError):
    """Печать уже открыта: второе открытие — только новой редакцией протокола."""


def get(name: str) -> Seal:
    for seal in SEALS:
        if seal.name == name:
            return seal
    raise KeyError(f"печати «{name}» нет в реестре")


def opened_path(data_dir: Path, seal: Seal) -> Path:
    return data_dir / "runs" / f"SEAL_OPENED_{seal.name}"


def is_open(data_dir: Path, seal: Seal) -> bool:
    return seal.opens_by == PROTOCOL and opened_path(data_dir, seal).exists()


def check_range(data_dir: Path, source: str, first: date, last: date) -> None:
    """Отказ, если диапазон задевает закрытую печать этого источника."""
    for seal in SEALS:
        if source not in seal.sources or last < seal.first or first > seal.last:
            continue
        if seal.opens_by == NEVER:
            raise SealedData(f"{source} {first}…{last}: печать «{seal.name}» — {seal.reason}")
        if not is_open(data_dir, seal):
            raise SealedData(
                f"{source} {first}…{last}: печать «{seal.name}» не открыта — {seal.reason}. "
                "Открывает принятый владельцем протокол (seal.registry.open_seal)"
            )


def check_read(data_dir: Path, source: str, day: date) -> None:
    """Отказ, если день источника под закрытой печатью."""
    check_range(data_dir, source, day, day)


def open_seal(data_dir: Path, name: str, record: dict) -> dict:
    """Открыть печать по принятому протоколу: атомарно создать файл открытия. Второй раз — отказ.

    `record` обязан назвать протокол (`protocol`), слова владельца с датой (`accepted`) и коммит
    (`commit`): открытие без принятого протокола — то, от чего печать и стоит.
    """
    seal = get(name)
    if seal.opens_by == NEVER:
        raise SealedData(f"печать «{name}» не открывается: {seal.reason}")
    missing = [k for k in ("protocol", "accepted", "commit") if not str(record.get(k, "")).strip()]
    if missing:
        raise ValueError(f"открытие печати без {', '.join(missing)}: нужен принятый протокол")
    path = opened_path(data_dir, seal)
    path.parent.mkdir(parents=True, exist_ok=True)
    full = {**record, "seal": name, "opened": datetime.now(UTC).isoformat(timespec="seconds")}
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(full, ensure_ascii=False, indent=2) + "\n")
    except FileExistsError as exc:
        raise SealAlreadyOpened(f"печать «{name}» уже открыта ({path})") from exc
    return full


def main() -> int:
    from collect.config import read_env

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    for seal in SEALS:
        state = (
            "не открывается"
            if seal.opens_by == NEVER
            else ("ОТКРЫТА" if is_open(data_dir, seal) else "закрыта")
        )
        sources = ", ".join(sorted(seal.sources))
        sys.stdout.write(f"{seal.name}: {sources} {seal.first}…{seal.last} — {state}\n")
        sys.stdout.write(f"  {seal.reason}\n")
        if seal.touched:
            sys.stdout.write(f"  уже читалось: {seal.touched}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
