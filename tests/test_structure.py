"""Устройство репозитория: каркас из концепции на месте, карта модулей не отстала, сторожа работают."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import archmap, check_leak, guard

ROOT = Path(__file__).resolve().parent.parent

#: Каталоги из раздела «Новый репозиторий» концепции.
PACKAGES = ("collect", "identity", "measure", "forecast", "ledger", "explain", "experiments")


@pytest.mark.parametrize("name", PACKAGES)
def test_package_exists_and_described(name: str) -> None:
    init = ROOT / name / "__init__.py"
    assert init.is_file(), f"нет пакета {name}/"
    assert init.read_text(encoding="utf-8").lstrip().startswith('"""'), "у пакета нет докстринга"


def test_archmap_is_current() -> None:
    text, missing = archmap.build()
    assert not missing, f"модули без описания: {missing}"
    current = archmap.OUT.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert current == text, "docs/ARCHMAP.md отстал: python -m scripts.archmap"


@pytest.mark.parametrize(
    "cmd",
    [
        "cat .env",
        "type .env.local",
        "Get-Content .env",
        "grep KEY .env",
        "head -n3 .env",
        "git push --force origin main",
        "git push -f",
    ],
)
def test_guard_blocks(cmd: str) -> None:
    assert guard.check_command(cmd) is not None


@pytest.mark.parametrize(
    "cmd",
    [
        "cut -d= -f1 .env",
        "cat .env.example",
        "git push --force-with-lease origin feature",
        "git push origin main",
        "python -m pytest",
        "grep -rn environment docs/",
    ],
)
def test_guard_allows(cmd: str) -> None:
    assert guard.check_command(cmd) is None


def test_leak_flags_data_and_secrets() -> None:
    bad = check_leak.problems(["snap/2026-12-07.parquet", ".env", "keys/server.pem"])
    assert len(bad) == 3


def test_leak_allows_code_and_fixtures() -> None:
    ok = check_leak.problems(
        [".env.example", "ledger/__init__.py", "tests/fixtures/sample.parquet"]
    )
    assert ok == []
