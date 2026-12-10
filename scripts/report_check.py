"""Хук конца ответа: отчёт о работе начинается сверкой с критерием (TM-13).

Перенесено из Nexus Smart Hub (`scripts/report_check.py`, HR-44, ADR-0073 там): если в
ходе с последней реплики человека была правка файла или коммит, а последнее сообщение не
несёт строки «Критерий:», хук один раз возвращает ход — сверить сделанное с критерием и
назвать сделанное сверх него и найденное по пути. Повторно ход не возвращается
(`stop_hook_active`).

Подключён в `.claude/settings.json` на событие Stop:

    python scripts/report_check.py

Ввод события — JSON со stdin: `hook_event_name`, `stop_hook_active`, `transcript_path`,
`last_assistant_message` (поля сняты живьём в Smart Hub 03.12.2026). Код 2 и текст в stderr —
«вернуть ход с причиной».

Хук на одной стандартной библиотеке. Неожиданность внутри — тихий выход с нулём: сторож,
падающий на собственной ошибке, мешает работать, и его первым отключают.

@invariant: ничего не пишет на диск и не ходит в сеть
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Final

#: Инструменты, правящие файлы, — работа, о которой отчитываются.
EDIT_TOOLS: Final = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})
SHELL_TOOLS: Final = frozenset({"Bash", "PowerShell"})
_COMMIT = re.compile(r"(^|[;&|]\s*|\s)git\s+commit\b")
#: Строка сверки: «Критерий:», в том числе жирным и пунктом списка.
_CRITERION = re.compile(r"^\s*(?:[-*]\s*)?\**Критерий\**\s*:", re.M)

REASON: Final = (
    "[report_check] TM-13: в этом ходе была правка или коммит, а отчёт не начинается "
    "сверкой. Первыми строками отчёта: «Критерий: … — достигнут или нет, чем проверено»; "
    "«Сверх критерия: что и зачем — или ничего»; «По пути: что найдено и куда записано "
    "(BACKLOG.md) или только названо». Найденное по пути не чинить — только назвать."
)


def _entries(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def _is_human_prompt(entry: dict[str, Any]) -> bool:
    """Реплика человека: запись user с текстом, а не результат инструмента и не служебная."""
    if entry.get("type") != "user" or entry.get("isMeta"):
        return False
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return not any(isinstance(c, dict) and c.get("type") == "tool_result" for c in content)
    return False


def did_work(entries: list[dict[str, Any]]) -> bool:
    """Была ли в ходе с последней реплики человека правка файла или коммит."""
    start = 0
    for i, entry in enumerate(entries):
        if _is_human_prompt(entry):
            start = i
    for entry in entries[start:]:
        if entry.get("type") != "assistant":
            continue
        for block in (entry.get("message") or {}).get("content") or []:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            name = block.get("name")
            if name in EDIT_TOOLS:
                return True
            command = str((block.get("input") or {}).get("command") or "")
            if name in SHELL_TOOLS and _COMMIT.search(command):
                return True
    return False


def has_criterion(message: str) -> bool:
    return bool(_CRITERION.search(message or ""))


def verdict(event: dict[str, Any]) -> str | None:
    """Причина вернуть ход — или None, если отчёт сверен или работы не было."""
    if event.get("hook_event_name") != "Stop" or event.get("stop_hook_active"):
        return None
    if has_criterion(str(event.get("last_assistant_message") or "")):
        return None
    path = Path(str(event.get("transcript_path") or ""))
    if not path.is_file():
        return None
    return REASON if did_work(_entries(path)) else None


def main() -> int:
    try:
        event = json.loads(sys.stdin.buffer.read() or b"{}")
        reason = verdict(event) if isinstance(event, dict) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return 0
    if reason is None:
        return 0
    sys.stderr.buffer.write((reason + "\n").encode("utf-8"))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
