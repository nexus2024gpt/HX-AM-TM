"""Карта модулей из докстрингов: назначение файла записано в одном месте — в его докстринге (TM-6).

    python -m scripts.archmap           # пересобрать docs/ARCHMAP.md
    python -m scripts.archmap --check   # CI: карта не отстала, у каждого модуля есть описание

Карта не пишется руками. Руками написанная карта расходится с кодом в первую неделю,
а расхождение при этом невидимо: документ выглядит законченным. Здесь она собирается
из кода, и CI краснеет, если файл карты не совпал со свежесобранным.

В карту входят пакеты верхнего уровня (каталог с `__init__.py`) и `.py` в корне.
Тесты и разведочные клоны не входят. Модуль без докстринга — ошибка, не пропуск:
«без описания» в карте означало бы, что назначение файла знает только автор.

@invariant: только чтение исходников (ast) — код модулей не импортируется и не выполняется
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "ARCHMAP.md"

#: Каталоги, которые карта не обходит: окружение, кэши, чужие клоны, тесты.
SKIP = {".git", ".venv", "venv", "__pycache__", "node_modules", "razvedka", "otchet", "tests"}

#: Корневые файлы вне карты. inventory.py — инструмент разведки, лежит локально и пока не в
#: репозитории (решение владельца 07.12.2026): в CI его нет, и карта с ним не сошлась бы.
#: Когда файл будет принят в репозиторий — убрать отсюда и пересобрать карту.
SKIP_FILES = {"inventory.py"}

HEADER = (
    "# Карта модулей\n\n"
    "Файл собирается скриптом `python -m scripts.archmap` из докстрингов модулей — "
    "руками не правится. CI сверяет его с кодом (`--check`).\n"
)


def first_line(doc: str) -> str:
    """Первая строка докстринга — одно предложение о назначении."""
    return doc.strip().splitlines()[0].strip()


def module_files() -> list[Path]:
    """Модули в порядке, не зависящем от ОС: сортировка по POSIX-пути."""
    found: list[Path] = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT)
        if any(part in SKIP or part.startswith(".") for part in rel.parts[:-1]):
            continue
        if len(rel.parts) == 1 and rel.name in SKIP_FILES:
            continue
        if len(rel.parts) > 1 and not (ROOT / rel.parts[0] / "__init__.py").is_file():
            continue  # каталог не пакет: не часть кода проекта
        found.append(rel)
    return sorted(found, key=lambda r: r.as_posix())


def build() -> tuple[str, list[str]]:
    """Текст карты и список модулей без докстринга."""
    missing: list[str] = []
    sections: dict[str, list[str]] = {}
    for rel in module_files():
        src = (ROOT / rel).read_text(encoding="utf-8")
        try:
            doc = ast.get_docstring(ast.parse(src))
        except SyntaxError as exc:
            missing.append(f"{rel.as_posix()}: не разобран ({exc.msg})")
            continue
        if not doc:
            missing.append(f"{rel.as_posix()}: нет докстринга")
            continue
        top = rel.parts[0] if len(rel.parts) > 1 else "(корень)"
        name = rel.as_posix() if rel.name != "__init__.py" else rel.parent.as_posix() + "/"
        sections.setdefault(top, []).append(f"- `{name}` — {first_line(doc)}")
    body = [HEADER]
    for top in sorted(sections):
        body.append(f"\n## {top}\n\n" + "\n".join(sections[top]) + "\n")
    return "".join(body), missing


def main(argv: list[str]) -> int:
    text, missing = build()
    if missing:
        print("[archmap] у модулей нет описания (TM-6):", *missing, sep="\n  ", file=sys.stderr)
        return 1
    if "--check" in argv:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current.replace("\r\n", "\n") != text:
            print(
                "[archmap] docs/ARCHMAP.md отстал от кода. Лечится: python -m scripts.archmap",
                file=sys.stderr,
            )
            return 1
        print("[archmap] карта актуальна")
        return 0
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"[archmap] записано: {OUT.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
