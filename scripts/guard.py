"""Хук помощника (Claude Code): не даёт вывести секреты и сделать необратимое, и линтит правки.

Подключён в `.claude/settings.json`; ввод — JSON хука со stdin, код 2 — «остановить и
донести причину до модели»:

    python scripts/guard.py            # PreToolUse для Bash/PowerShell
    python scripts/guard.py --post     # PostToolUse для Edit/Write: ruff по правленому .py

Что запрещает PreToolUse (TM-4):
  - прочитать `.env` так, что значения попадут в вывод (cat, type, Get-Content, grep …):
    вывод уходит в журнал сессии, а ключ в журнале — уже утечка. Имена переменных —
    `cut -d= -f1 .env`; образец `.env.example` читать можно;
  - `git push --force` / `-f` (без `--force-with-lease`): переписанная история публичного
    репозитория не отзывается.

Хук на одной стандартной библиотеке. Неожиданная ошибка внутри хука — тихий выход с кодом 0:
сторож, падающий на собственном баге, блокирует работу целиком, и его первым отключают.

@invariant: ничего не пишет на диск и не ходит в сеть; ruff запускается только на чтение
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Читалки: команды, печатающие содержимое файла.
READERS = r"(?:cat|type|bat|more|less|head|tail|grep|rg|egrep|fgrep|sed|awk|gc|get-content|select-string|sls|nl|od|xxd|strings|source)"

#: Обращение к `.env` и его вариантам, кроме образца `.env.example`.
ENV_FILE = r"(?<![\w.-])\.env(?:\.(?!example\b)[\w.-]+)?(?![\w.-])"

READ_ENV = re.compile(rf"(?<![\w-]){READERS}\b[^|;&\n]*{ENV_FILE}", re.IGNORECASE)
NAMES_ONLY = re.compile(r"cut\s+-d\s*=\s*-f\s*1\b")
FORCE_PUSH = re.compile(
    r"git\s+push\b(?=[^|;&\n]*\s(?:--force(?!-with-lease)\b|-f\b))", re.IGNORECASE
)


def check_command(cmd: str) -> str | None:
    """Причина запрета или None."""
    if FORCE_PUSH.search(cmd):
        return "git push --force переписывает историю публичного репозитория. Нужен --force-with-lease и слово владельца."
    if READ_ENV.search(cmd) and not NAMES_ONLY.search(cmd):
        return "значения .env не выводятся (вывод уходит в журнал сессии). Имена: cut -d= -f1 .env"
    return None


def pre(payload: dict) -> int:
    cmd = (payload.get("tool_input") or {}).get("command") or ""
    reason = check_command(cmd)
    if reason:
        print(f"[guard] остановлено: {reason}", file=sys.stderr)
        return 2
    return 0


def ruff_cmd() -> list[str]:
    for exe in (ROOT / ".venv" / "Scripts" / "ruff.exe", ROOT / ".venv" / "bin" / "ruff"):
        if exe.is_file():
            return [str(exe)]
    return []


def post(payload: dict) -> int:
    path = (payload.get("tool_input") or {}).get("file_path") or ""
    if not path.endswith(".py"):
        return 0
    cmd = ruff_cmd()
    if not cmd:
        return 0
    # Относительный путь, а не абсолютный: хук получает его с буквой диска в нижнем регистре
    # (`d:\...`), и glob из `per-file-ignores` (`scripts/*`) тогда не совпадает с корнем
    # проекта — ruff начинает ругаться на print в скриптах. relpath регистр диска не различает.
    # Файлы вне проекта (временные, черновики) не проверяются вовсе.
    try:
        rel = os.path.relpath(path, ROOT)
    except ValueError:
        return 0
    if rel.startswith(".."):
        return 0
    done = subprocess.run(
        [*cmd, "check", "--output-format", "concise", rel],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if done.returncode != 0:
        print(f"[guard] ruff нашёл замечания в {path}:\n{done.stdout.strip()}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str]) -> int:
    try:
        raw = sys.stdin.read() if not sys.stdin.isatty() else ""
        payload = json.loads(raw) if raw.strip() else {}
        return post(payload) if "--post" in argv else pre(payload)
    except Exception:  # noqa: BLE001 — хук-сторож не должен ронять работу на собственной ошибке
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
