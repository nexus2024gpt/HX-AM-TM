"""Доктор среды: пакеты, каталог данных, база, ключи — одной командой, без вывода значений.

    python -m scripts.check_env

Что проверяется (блокирующее — ✗, остальное — предупреждение ·):
  - Python не старше 3.13 и пакеты из requirements.txt импортируются;
  - TM_DATA_DIR существует и доступен на запись (данные живут вне репозитория, TM-4);
  - DATABASE_URL: подключение, версия сервера, кодировка базы;
  - ключи: DEEPSEEK_API_KEY, YOUTUBE_API_KEY, WIKIMEDIA_USER_AGENT — только «задан / не задан».

Значения переменных не печатаются никогда: вывод уходит в журнал сессии (TM-4).
Зависимостей кроме стандартной библиотеки у самого доктора нет — иначе он не смог бы
сообщить, что пакеты не установлены. `.env` читается тут же, без python-dotenv.

@invariant: ничего не пишет на диск (кроме пробного файла в TM_DATA_DIR, который удаляется)
"""

from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Нижняя граница Python — та же, что `requires-python` в pyproject.toml.
MIN_PYTHON = (3, 13)

#: Импортируемое имя пакета для каждой строки requirements.txt.
PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "sklearn", "psycopg", "httpx")

#: Ключи: имя → блокирует ли отсутствие работу (нет — этап 3 концепции).
KEYS = {
    "DEEPSEEK_API_KEY": "модель для тождества новых названий и интерпретации",
    "YOUTUBE_API_KEY": "сбор YouTube (этап 3); нужен ключ с включённым YouTube Data API v3",
    "WIKIMEDIA_USER_AGENT": "обязателен по правилам API Wikimedia",
}


def read_env() -> dict[str, str]:
    path = ROOT / ".env"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            out[name.strip()] = value.strip()
    return out


def check_python() -> list[str]:
    have = sys.version_info[:2]
    if have < MIN_PYTHON:
        return [f"✗ Python {have[0]}.{have[1]}: нужен {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+"]
    return [f"✓ Python {have[0]}.{have[1]}"]


def check_packages() -> list[str]:
    lines = []
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            lines.append(f"✓ {name} {getattr(mod, '__version__', '')}".rstrip())
        except ImportError:
            lines.append(f"✗ {name}: не установлен (pip install -r requirements-dev.txt)")
    return lines


def check_data_dir(env: dict[str, str]) -> list[str]:
    raw = env.get("TM_DATA_DIR", "")
    if not raw:
        return ["✗ TM_DATA_DIR не задан в .env (scripts/setup-dev.ps1)"]
    path = Path(raw)
    if not path.is_dir():
        return [f"✗ TM_DATA_DIR: каталога нет ({path})"]
    try:
        with tempfile.NamedTemporaryFile(dir=path):
            pass
    except OSError as exc:
        return [f"✗ TM_DATA_DIR: запись не удалась ({exc.__class__.__name__})"]
    return [f"✓ TM_DATA_DIR: {path} доступен на запись"]


def check_db(env: dict[str, str]) -> list[str]:
    dsn = env.get("DATABASE_URL", "")
    if not dsn:
        return ["✗ DATABASE_URL не задан (scripts/db-setup.ps1)"]
    try:
        import psycopg
    except ImportError:
        return ["✗ база: psycopg не установлен"]
    try:
        with psycopg.connect(dsn, connect_timeout=5) as conn:
            version = conn.execute("SHOW server_version").fetchone()
            enc = conn.execute("SHOW server_encoding").fetchone()
    except psycopg.Error as exc:
        return [f"✗ база: подключение не удалось ({exc.__class__.__name__})"]
    ok = enc is not None and enc[0] == "UTF8"
    mark = "✓" if ok else "✗"
    return [
        f"{mark} база: PostgreSQL {version[0] if version else '?'}, кодировка {enc[0] if enc else '?'}"
    ]


def check_keys(env: dict[str, str]) -> list[str]:
    return [
        f"{'✓' if env.get(name) else '·'} {name}: {'задан' if env.get(name) else 'не задан'} — {why}"
        for name, why in KEYS.items()
    ]


def main() -> int:
    env = read_env()
    lines = [
        *check_python(),
        *check_packages(),
        *check_data_dir(env),
        *check_db(env),
        *check_keys(env),
    ]
    print("\n".join(lines))
    failed = [line for line in lines if line.startswith("✗")]
    if failed:
        print(f"\n[check_env] блокирующих проблем: {len(failed)}", file=sys.stderr)
        return 1
    print("\n[check_env] среда готова")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
