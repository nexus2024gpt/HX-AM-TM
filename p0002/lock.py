"""Замок отложенного периода 0002: `runs/HOLDOUT_OPENED_0002` (протокол 0002, §11).

Одноразовость проверки держится на **периоде**, а не на прогоне: в 0001 новый коммит давал новый `run_id`, и
его тоже можно было оценить (ревью итога 0001, §2). Здесь первое открытие создаёт файл-замок атомарно
(режим «создать, если нет»), второе отклоняется без исключений. Сбой после создания замка тоже считается
открытием. Внутри — JSON: `run_id` всех порогов, git sha, хэши протокола и выборки обучения, время.

Замок — файл на машине владельца, а не криптографическая защита; поэтому его содержимое копируется в
закоммиченный итог.

@invariant: замок не удаляется и не перезаписывается кодом; второе открытие — `HoldoutAlreadyOpened`
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

LOCK_NAME = "HOLDOUT_OPENED_0002"


class HoldoutAlreadyOpened(RuntimeError):
    """Отложенный период 0002 уже открыт: второе открытие — только новой редакцией протокола."""


def lock_path(data_dir: Path) -> Path:
    return data_dir / "runs" / LOCK_NAME


def is_open(data_dir: Path) -> bool:
    return lock_path(data_dir).exists()


def read(data_dir: Path) -> dict:
    """Содержимое замка; `FileNotFoundError`, если период не открыт."""
    return json.loads(lock_path(data_dir).read_text(encoding="utf-8"))


def open_period(data_dir: Path, record: dict) -> dict:
    """Открыть период: атомарно создать замок с `record` (+ время). Если замок есть — отказ."""
    path = lock_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    full = {**record, "opened": datetime.now(UTC).isoformat(timespec="seconds")}
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(full, ensure_ascii=False, indent=2) + "\n")
    except FileExistsError as exc:
        raise HoldoutAlreadyOpened(
            f"отложенный период 0002 уже открыт ({path}); второе открытие — только новой редакцией протокола"
        ) from exc
    return full
