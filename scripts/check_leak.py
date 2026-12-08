"""Сторож данных: снимки площадок и выгрузки не уходят в git (TM-4).

    python -m scripts.check_leak             # всё отслеживаемое git (прогон CI)
    python -m scripts.check_leak --pending   # только то, что готово к коммиту (pre-commit)

Секреты по форме ловит gitleaks (отдельный прогон в CI). Здесь — второе: данные.
Репозиторий публичный, а данные площадок чужие и тяжёлые: parquet-снимок в истории
не отзывается и раздувает клон навсегда. Проверка смотрит на расширение и размер,
а не на содержимое: тяжёлый файл данных узнаётся по весу, а не по форме.

Что считается нарушением:
  - файл с расширением данных (`.parquet`, `.feather`, `.arrow`, `.db`, `.sqlite3`, дамп);
  - любой файл тяжелее порога `MAX_BYTES`, кроме явно перечисленных в `HEAVY_OK`;
  - `.env` и файлы ключей (`.env.*` кроме `.env.example`, `*.pem`, `*.key`).

Образец из 2–3 строк для теста кладётся в `tests/fixtures/` и проходит по размеру.

@invariant: только чтение (git ls-files / git diff --cached) — ни сети, ни записи
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Тяжелее — это уже не код и не документ.
MAX_BYTES = 1_000_000

#: Расширения данных и дампов.
DATA_EXT = re.compile(r"\.(parquet|feather|arrow|db|sqlite3?|dump|sql\.gz|csv\.gz)$", re.I)

#: Хранилища ключей. `.env.example` — образец, ему можно.
SECRET_NAME = re.compile(r"(^|/)(\.env(\..+)?|.*\.pem|.*\.key|id_rsa.*)$", re.I)

#: Файлы, которым вес разрешён, — по одному и с причиной.
HEAVY_OK: dict[str, str] = {}


def git_names(*args: str) -> list[str]:
    """Имена файлов от git: `-z`, чтобы кириллица и пробелы в путях не квотировались."""
    out = subprocess.run(
        ["git", *args, "-z"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    return [p for p in out.split("\0") if p]


def candidates(pending: bool) -> list[str]:
    if pending:
        return git_names("diff", "--cached", "--name-only", "--diff-filter=ACMR")
    return git_names("ls-files")


def problems(paths: list[str]) -> list[str]:
    found: list[str] = []
    for rel in paths:
        if rel.endswith(".env.example"):
            continue
        if SECRET_NAME.search(rel):
            found.append(f"{rel}: файл ключей или окружения не коммитится")
            continue
        if DATA_EXT.search(rel) and not rel.startswith("tests/fixtures/"):
            found.append(f"{rel}: расширение данных — место им в TM_DATA_DIR, не в git")
            continue
        p = ROOT / rel
        if p.is_file() and p.stat().st_size > MAX_BYTES and rel not in HEAVY_OK:
            mb = p.stat().st_size / 1_000_000
            found.append(f"{rel}: {mb:.1f} МБ — тяжелее порога {MAX_BYTES // 1_000_000} МБ")
    return found


def main(argv: list[str]) -> int:
    bad = problems(candidates("--pending" in argv))
    if bad:
        print("[check_leak] в git не пускаем (TM-4):", *bad, sep="\n  ", file=sys.stderr)
        return 1
    print("[check_leak] чисто")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
