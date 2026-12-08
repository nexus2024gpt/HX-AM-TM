"""Настройки сборщиков из `.env`: каталог данных и User-Agent. Только стандартная библиотека.

`.env` читается без python-dotenv: набор переменных мал, а лишняя зависимость (TM-7) ради
пяти строк не нужна. Значения ключей здесь не логируются никогда (TM-4).

@invariant: ничего не пишет на диск; не выводит значений переменных
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_env(path: Path | None = None) -> dict[str, str]:
    """Переменные из `.env` проекта; пустой словарь, если файла нет. Окружение процесса сильнее файла."""
    env_path = path or ROOT / ".env"
    out: dict[str, str] = {}
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                name, value = line.split("=", 1)
                out[name.strip()] = value.strip()
    for name in list(out):
        if name in os.environ:
            out[name] = os.environ[name]
    return out


@dataclass(frozen=True)
class Settings:
    """Что нужно сборщикам: куда класть данные и как представляться источникам."""

    data_dir: Path
    user_agent: str

    @classmethod
    def load(cls) -> Settings:
        env = read_env()
        data_dir = env.get("TM_DATA_DIR", "")
        agent = env.get("WIKIMEDIA_USER_AGENT", "")
        if not data_dir:
            raise RuntimeError("TM_DATA_DIR не задан в .env (scripts/setup-dev.ps1)")
        if not agent:
            raise RuntimeError(
                "WIKIMEDIA_USER_AGENT не задан в .env: Wikimedia требует его по правилам API"
            )
        return cls(data_dir=Path(data_dir), user_agent=agent)
