"""Охват среды: какие страны, какое окно, какие пороги, где лежат файлы (концепция §11; ADR-0007 §1, §4).

Страны — классы видимости `full` и `partial` из `countries.visibility` (45 и 12 на 10.12.2026); невидимые
не входят, их представляют языковые узлы (этап 1). Окно — обучение 06.02.2023 – 31.12.2025: резерв 2026 года
под печатью. Пороги — абсолютные θ протоколов 0001 и 0002; порог страны θ_c не считается: он берётся из
квантилей обучения конкретного протокола.

@invariant: окно не выходит за 31.12.2025
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from countries.visibility import ALL, WINDOW_FIRST, WINDOW_LAST, output_path

SCOPE_CLASSES = ("full", "partial")
#: Абсолютные пороги протоколов 0001 и 0002 (просмотров в день).
THETAS = (90, 200, 500)


def countries(data_dir: Path, classes: tuple[str, ...] = SCOPE_CLASSES) -> tuple[str, ...]:
    """Страны охвата по классам видимости за всё окно."""
    table = pd.read_parquet(output_path(data_dir))
    overall = table[(table["year"] == ALL) & table["visibility"].isin(classes)]
    return tuple(sorted(overall["country_code"]))


def world_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "world"


def months(first: date = WINDOW_FIRST, last: date = WINDOW_LAST) -> list[str]:
    out, y, m = [], first.year, first.month
    while (y, m) <= (last.year, last.month):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out
