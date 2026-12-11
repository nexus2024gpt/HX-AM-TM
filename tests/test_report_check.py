"""Хук отчёта (TM-13): ход с правкой без строки «Критерий:» возвращается, остальное — нет."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import report_check as rc


def _human(text: str) -> dict:
    return {"type": "user", "message": {"content": text}}


def _tool_result() -> dict:
    return {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}}


def _tool(name: str, **inp: str) -> dict:
    block = {"type": "tool_use", "name": name, "input": inp}
    return {"type": "assistant", "message": {"content": [block]}}


def _event(tmp_path: Path, entries: list[dict], message: str, **extra: object) -> dict:
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")
    return {
        "hook_event_name": "Stop",
        "transcript_path": str(path),
        "last_assistant_message": message,
        **extra,
    }


def test_edit_without_criterion_returns_turn(tmp_path: Path) -> None:
    entries = [_human("сделай"), _tool("Edit", file_path="a.py"), _tool_result()]
    assert rc.verdict(_event(tmp_path, entries, "Готово.")) == rc.REASON


def test_criterion_line_passes(tmp_path: Path) -> None:
    entries = [_human("сделай"), _tool("Write", file_path="a.py")]
    msg = "**Критерий:** тесты зелёные — достигнут.\nСверх критерия: ничего."
    assert rc.verdict(_event(tmp_path, entries, msg)) is None


def test_commit_in_shell_counts_as_work(tmp_path: Path) -> None:
    entries = [_human("закоммить"), _tool("Bash", command="cd x && git commit -m t")]
    assert rc.verdict(_event(tmp_path, entries, "Закоммитил.")) == rc.REASON


def test_reading_only_is_not_work(tmp_path: Path) -> None:
    entries = [_human("посмотри"), _tool("Bash", command="git log --oneline"), _tool_result()]
    assert rc.verdict(_event(tmp_path, entries, "Вот что видно.")) is None


def test_work_before_last_human_prompt_does_not_count(tmp_path: Path) -> None:
    entries = [_human("сделай"), _tool("Edit", file_path="a.py"), _human("а что там?")]
    assert rc.verdict(_event(tmp_path, entries, "Ответ.")) is None


def test_second_stop_is_not_returned(tmp_path: Path) -> None:
    entries = [_human("сделай"), _tool("Edit", file_path="a.py")]
    assert rc.verdict(_event(tmp_path, entries, "Готово.", stop_hook_active=True)) is None


def test_missing_transcript_is_silent() -> None:
    event = {"hook_event_name": "Stop", "transcript_path": "нет/такого.jsonl"}
    assert rc.verdict(event) is None
