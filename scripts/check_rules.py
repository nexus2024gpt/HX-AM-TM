"""Реестр правил проекта: чем защищено каждое TM-правило и что делать, когда сработало (TM-11).

    python -m scripts.check_rules            # прогон: карта защиты, находки, итог
    python -m scripts.check_rules --rules    # только карта защиты, без прогона проверок
    python -m scripts.check_rules --strict   # предупреждения тоже валят прогон

Перенесено из Nexus Smart Hub (`scripts/check_rules.py`, HR-27) в малом объёме: там реестр
на три тысячи строк сторожит сорок правил, здесь правил тринадцать и проверок пять.

**Три уровня, и разница между ними — цена ложного срабатывания.**
  - `block` — инвариант: проверка смотрит на факт и ошибаться не может; валит прогон;
  - `warn` — эвристика: может ошибаться, поэтому не останавливает, но ответ обязателен;
  - `review` — машиной не проверяется, записано с причиной. Эта строка отличает
    «проверено» от «никто не смотрел»: правило уровня `review` не объявляется соблюдённым.

**Что делать, когда предупредило** (TM-11), исходов три:
  1. починить;
  2. признать — маркер `# rule:TM-N — причина` в строке (причина не короче 12 знаков);
     признания считаются в итоге;
  3. оспорить саму проверку — отдельным изменением с причиной.
Убрать проверку из реестра или понизить уровень, чтобы стало зелено, нельзя.

Сторожа, которые живут в других местах (тесты, триггеры базы, CI), здесь не повторяются:
реестр называет их в поле `by`, а сам проверяет только то, чего не проверяет никто.

@invariant: только чтение файлов и `git log` — ни сети, ни записи
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BLOCK, WARN, REVIEW = "block", "warn", "review"
LEVEL_MARK = {BLOCK: "■ валит", WARN: "▲ предупреждает", REVIEW: "· только ревью"}

#: Признание предупреждения в строке кода или файла зависимостей.
ACK = re.compile(r"#\s*rule:(TM-\d+)\s*[—-]\s*(.{12,})")

#: Каталоги, которые не принадлежат коду проекта.
SKIP_DIRS = frozenset({".venv", "razvedka", "otchet", ".git", "__pycache__", ".ruff_cache"})

#: Тесты подкладывают образцы нарушений строками — это не вызовы и не признания.
TESTS = "tests"

#: Единый вход к модели (TM-3). Пока его нет, вызовов модели в коде быть не должно.
LLM_ENTRY: tuple[str, ...] = ()
LLM_CALL = re.compile(r"api\.deepseek\.com|chat/completions")

#: Источники под замками (lock/registry.py): A, B, C и архив Google — и признак проверки замка в модуле,
#: читающем их (TM-8). До ревизии правил 11.12.2026 (Р4) проверялись только B и C.
LOCKED_SOURCES = re.compile(
    r"wikimedia_top_per_(?:country|project)|wikimedia_country_project_page|google_trend_archive"
    r"|SOURCE_[ABC]\b|SOURCE_GTA\b"
)
LOCK_CALL = re.compile(r"\bcheck_(?:read|range)\(")
#: Освобождены только те, кто пишет снимки или читает названия, а не просмотры: сборщики-загрузчики,
#: тождество, сам реестр. Сборщик, который **считает** по снимкам (`collect/coverage.py`), не освобождён.
LOCK_EXEMPT_DIRS = ("identity", "lock", "tests", "scripts")
LOCK_EXEMPT_FILES = (
    "collect/wikimedia.py",
    "collect/wikimedia_top.py",
    "collect/wikimedia_topproject.py",
)

#: Тексты решений владельца, правка которых — «Правило вслух» (TM-10).
RULE_FILES = ("CLAUDE.md",)
ALOUD = "Правило вслух"


@dataclass(frozen=True)
class Finding:
    rule: str
    where: str
    text: str
    fix: str


@dataclass(frozen=True)
class Rule:
    """Строка реестра: правило, уровень, чем сторожится или почему не сторожится."""

    id: str
    level: str
    by: str = ""
    why: str = ""
    check: Callable[[], list[Finding]] | None = None
    #: Работает ли то, что правило описывает: «действует» или «частично: …».
    status: str = "действует"


def _py_files() -> list[Path]:
    out = []
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if SKIP_DIRS.intersection(rel.parts) or rel.name == "inventory.py":
            continue
        out.append(rel)
    return sorted(out)


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout


# ---------------------------------------------------------------- проверки


def check_registry_matches_claude() -> list[Finding]:
    """Каждое TM-правило свода есть в реестре, и в реестре нет правил, которых нет в своде."""
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    in_claude = set(re.findall(r"^\|\s*\*\*(TM-\d+)\*\*\s*\|", text, re.M))
    in_registry = {r.id for r in RULES}
    out = [
        Finding(
            "TM-11",
            "CLAUDE.md",
            f"{rid} есть в своде, но не в реестре",
            f"добавить строку {rid} в RULES scripts/check_rules.py",
        )
        for rid in sorted(in_claude - in_registry)
    ]
    out += [
        Finding(
            "TM-11",
            "scripts/check_rules.py",
            f"{rid} есть в реестре, но не в своде CLAUDE.md",
            "правило снимается вслух (TM-10) — вместе со строкой реестра",
        )
        for rid in sorted(in_registry - in_claude)
    ]
    return out


def check_work_map() -> list[Finding]:
    """Каждый скилл проекта и каждый скрипт `scripts/` назван в карте работы `docs/RABOTA.md`."""
    path = ROOT / "docs" / "RABOTA.md"
    if not path.is_file():
        return [Finding("TM-11", "docs/RABOTA.md", "карты работы нет", "завести docs/RABOTA.md")]
    text = path.read_text(encoding="utf-8")
    names = [p.name for p in sorted((ROOT / ".claude" / "skills").glob("*/")) if p.is_dir()]
    names += [p.stem for p in sorted((ROOT / "scripts").glob("*.py")) if p.stem != "__init__"]
    names += [p.name for p in sorted((ROOT / "scripts").glob("*.ps1"))]
    return [
        Finding(
            "TM-11",
            "docs/RABOTA.md",
            f"«{name}» не назван в карте работы",
            f"добавить «{name}» в таблицу инструментов или скиллов docs/RABOTA.md",
        )
        for name in names
        if name not in text
    ]


def check_requirements_reasons() -> list[Finding]:
    """У каждой зависимости строкой выше — комментарий с причиной (TM-7)."""
    out = []
    for name in ("requirements.txt", "requirements-dev.txt"):
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            item = line.strip()
            if not item or item.startswith(("#", "-r")) or ACK.search(line):
                continue
            above = lines[i - 1].strip() if i else ""
            if not above.startswith("#"):
                out.append(
                    Finding(
                        "TM-7",
                        f"{name}:{i + 1}",
                        f"«{item}» без обоснования строкой выше",
                        "комментарий над строкой: зачем и что взято вместо",
                    )
                )
    return out


def check_model_calls() -> list[Finding]:
    """Обращение к модели — только в модуле единого входа (TM-3)."""
    out = []
    for rel in _py_files():
        if rel.as_posix() in LLM_ENTRY or rel.as_posix() == "scripts/check_rules.py":
            continue
        if rel.parts[0] == TESTS:
            continue
        for i, line in enumerate((ROOT / rel).read_text(encoding="utf-8").splitlines(), 1):
            if LLM_CALL.search(line) and not ACK.search(line):
                out.append(
                    Finding(
                        "TM-3",
                        f"{rel.as_posix()}:{i}",
                        "обращение к модели мимо единого входа",
                        "вызов — через единый вход с журналом; новый вход — в LLM_ENTRY",
                    )
                )
    return out


def check_rules_aloud() -> list[Finding]:
    """Коммит ветки, правящий свод правил, назван «Правило вслух» (TM-10)."""
    shas = _git("log", "--format=%h", "origin/main..HEAD")
    if shas is None:  # нет origin/main (неглубокий клон в CI) — проверять не с чем
        return []
    out = []
    for sha in shas.split():
        touched = set((_git("show", "--name-only", "--format=", sha) or "").split("\n"))
        message = _git("show", "--no-patch", "--format=%B", sha) or ""
        if touched.intersection(RULE_FILES) and ALOUD not in message:
            out.append(
                Finding(
                    "TM-10",
                    f"коммит {sha}",
                    "правит свод правил, но не назван «Правило вслух»",
                    "правка правила — отдельный коммит «Правило вслух: было → стало, почему»",
                )
            )
    return out


def registered_measurers() -> list[tuple[str, str]]:
    """(имя, файл) каждого класса с декоратором `register` в `measure/` — по разбору кода, без импорта."""
    out = []
    for path in sorted((ROOT / "measure").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            decorators = {
                d.id if isinstance(d, ast.Name) else getattr(d, "attr", "")
                for d in node.decorator_list
            }
            if "register" not in decorators:
                continue
            for stmt in node.body:
                target = (
                    getattr(stmt, "target", None) or (getattr(stmt, "targets", None) or [None])[0]
                )
                value = getattr(stmt, "value", None)
                if (
                    isinstance(target, ast.Name)
                    and target.id == "name"
                    and isinstance(value, ast.Constant)
                ):
                    out.append((str(value.value), path.relative_to(ROOT).as_posix()))
    return out


def check_measurer_tests() -> list[Finding]:
    """У каждого измерителя есть тесты на синтетике и на нуле (ADR-0007 П1)."""
    tests = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((ROOT / "tests").glob("test_*.py"))
    )
    out = []
    for name, where in registered_measurers():
        for suffix, what in (
            ("recovers_known", "синтетике с известным ответом"),
            ("null", "нулевых данных"),
        ):
            if f"def test_{name}_{suffix}(" not in tests:
                out.append(
                    Finding(
                        "TM-9",
                        where,
                        f"измеритель «{name}» без теста на {what}",
                        f"tests/: def test_{name}_{suffix}() — до применения к данным",
                    )
                )
    return out


def check_lock_readers() -> list[Finding]:
    """Модуль, называющий источник под замком, проверяет замок (TM-8)."""
    out = []
    for rel in _py_files():
        if rel.parts[0] in LOCK_EXEMPT_DIRS or rel.as_posix() in LOCK_EXEMPT_FILES:
            continue
        text = (ROOT / rel).read_text(encoding="utf-8")
        if LOCKED_SOURCES.search(text) and not LOCK_CALL.search(text) and not ACK.search(text):
            out.append(
                Finding(
                    "TM-8",
                    rel.as_posix(),
                    "читает источник под замком без lock.check_read / check_range",
                    "перед чтением просмотров — lock.registry.check_range(data_dir, источник, с, по)",
                )
            )
    return out


# ---------------------------------------------------------------- реестр

RULES: tuple[Rule, ...] = (
    Rule("TM-1", BLOCK, by="триггер `journal_append_only` в базе; `tests/test_store.py`"),
    Rule(
        "TM-2",
        REVIEW,
        why="«на глаз» и владелец числа в тексте машиной не различаются; итоги реестров "
        "и числа документов — пересчитываются кодом при правке",
    ),
    Rule(
        "TM-3",
        WARN,
        by="этот реестр: вызов модели вне единого входа",
        check=check_model_calls,
        status="частично: единого входа ещё нет, модель в коде не вызывается",
    ),
    Rule(
        "TM-4",
        BLOCK,
        by="хук `scripts/guard.py`; `check_leak` в pre-commit и CI; gitleaks (`secrets.yml`)",
    ),
    Rule(
        "TM-5",
        REVIEW,
        why="смысл «нет данных» различает код каждого шага; присутствие страны — "
        "`tests/test_presence.py`, исход в журнале — `b_present`",
    ),
    Rule("TM-6", BLOCK, by="`scripts.archmap --check` в pre-commit и CI"),
    Rule(
        "TM-7",
        WARN,
        by="этот реестр: зависимость без комментария",
        check=check_requirements_reasons,
    ),
    Rule(
        "TM-8",
        BLOCK,
        by="замок периода 0002 (`p0002/lock.py`), замки на данные (`lock/registry.py`), границы данных "
        "(`p0002/bounds.py`, `live/window.py`) и их тесты с мутациями",
    ),
    Rule(
        "TM-8",
        WARN,
        by="этот реестр: модуль называет A, B, C или архив Google и не зовёт проверку замка",
        check=check_lock_readers,
    ),
    Rule(
        "TM-9",
        REVIEW,
        why="подгонку видно только сравнением протокола до расчёта с расчётом; держит "
        "протокол, записанный до прогона, и принятие владельцем",
    ),
    Rule(
        "TM-9",
        BLOCK,
        by="этот реестр: измеритель `@register` без тестов `_recovers_known` и `_null`",
        check=check_measurer_tests,
    ),
    Rule(
        "TM-10",
        WARN,
        by="этот реестр: коммит ветки, правящий CLAUDE.md, без «Правило вслух»; "
        "соседние решения — скилл `izmenenie-pravila`",
        check=check_rules_aloud,
    ),
    Rule(
        "TM-11",
        BLOCK,
        by="этот реестр: свод ↔ реестр; карта работы называет все скрипты и скиллы",
        check=lambda: check_registry_matches_claude() + check_work_map(),
    ),
    Rule(
        "TM-12",
        REVIEW,
        why="откуда взят факт — из замера или из текста — видно только по ходу работы; "
        "держит ответ с датой и командой замера",
    ),
    Rule(
        "TM-13",
        WARN,
        by="хук `scripts/report_check.py` (событие Stop): отчёт без строки «Критерий:»",
    ),
)


def acknowledgements() -> list[tuple[str, str]]:
    """Признания `# rule:TM-N — причина` в коде и файлах зависимостей."""
    out = []
    paths = [*_py_files(), Path("requirements.txt"), Path("requirements-dev.txt")]
    for rel in paths:
        for i, line in enumerate((ROOT / rel).read_text(encoding="utf-8").splitlines(), 1):
            match = ACK.search(line)
            if match and rel.as_posix() != "scripts/check_rules.py" and rel.parts[0] != TESTS:
                out.append((match.group(1), f"{rel.as_posix()}:{i}"))
    return out


def print_map() -> None:
    print("Реестр правил: чем защищено каждое")
    for rule in RULES:
        guard = rule.by or f"НИЧЕМ — {rule.why}"
        status = "" if rule.status == "действует" else f"  [{rule.status}]"
        print(f"  {rule.id:6} {LEVEL_MARK[rule.level]:16} {guard}{status}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rules", action="store_true", help="только карта защиты")
    parser.add_argument("--strict", action="store_true", help="предупреждения валят прогон")
    parser.add_argument("--quiet", action="store_true", help="без карты: находки и итог")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not args.quiet:
        print_map()
    if args.rules:
        return 0

    blocks: list[Finding] = []
    warns: list[Finding] = []
    for rule in RULES:
        if rule.check is None:
            continue
        found = rule.check()
        (blocks if rule.level == BLOCK else warns).extend(found)
    for finding in blocks + warns:
        mark = "✗" if finding in blocks else "[внимание]"
        print(f"{mark} {finding.rule} {finding.where}: {finding.text} → {finding.fix}")

    acks = acknowledgements()
    by_level = {lvl: sum(r.level == lvl for r in RULES) for lvl in (BLOCK, WARN, REVIEW)}
    print(
        f"итог: правил {len({r.id for r in RULES})}, строк реестра {len(RULES)} (валит "
        f"{by_level[BLOCK]}, предупреждает {by_level[WARN]}, только ревью {by_level[REVIEW]}); "
        f"нарушений {len(blocks)}, "
        f"предупреждений {len(warns)}, признаний {len(acks)}"
    )
    if warns:
        print("на каждое предупреждение — исход: починить, признать, оспорить (TM-11)")
    return 1 if blocks or (args.strict and warns) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
