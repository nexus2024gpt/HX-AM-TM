"""Карточка страны или языкового узла одной командой (концепция §12, этап 2).

    python -m countries.card DE        # страна: видимость по годам, наличие в B, слои шаблона
    python -m countries.card ru        # языковой узел: раздел C, правило вывода

Карточка показывает то, что есть, и прямо называет то, чего нет: слой шаблона без подключённого источника —
«нет данных: источник не подключён», а не пустое место (TM-5). Слои 1–6 подключаются на этапе 1 (реестр
источников) и дописываются сюда по одному.

Наличие страны в B и раздела в C проверяется по последнему снимку до печати 2021–2022: последние дни
сборов не запечатаны (`seal.registry`).

@invariant: только чтение; печать проверяется до чтения снимка
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from countries.visibility import ALL, LANGUAGE_NODES, output_path
from seal.registry import SOURCE_B, SOURCE_C, check_read

#: Слои шаблона страны (концепция §4.3). Слой 0 — видимость; остальные ждут источников этапа 1.
LAYERS = (
    (1, "доступ (мембрана)"),
    (2, "технологическая среда распространения"),
    (3, "устойчивый резонатор"),
    (4, "динамический резонатор"),
    (5, "каналы (пары стран)"),
    (6, "динамика восприятия"),
)
NO_SOURCE = "нет данных: источник не подключён (этап 1, реестр источников)"


def latest_snapshot(data_dir: Path, source: str) -> tuple[date, Path] | None:
    files = sorted((data_dir / "snapshots" / source).glob("date=*.parquet"))
    if not files:
        return None
    day = date.fromisoformat(files[-1].stem.removeprefix("date="))
    check_read(data_dir, source, day)
    return day, files[-1]


def snapshot_values(data_dir: Path, source: str, column: str) -> tuple[date | None, set[str]]:
    found = latest_snapshot(data_dir, source)
    if found is None:
        return None, set()
    day, path = found
    return day, set(pd.read_parquet(path, columns=[column])[column].unique())


def render_country(
    code: str, visibility: pd.DataFrame, b_day: date | None, b_codes: set[str]
) -> str:
    rows = visibility[visibility["country_code"] == code]
    lines = [f"Страна {code}"]
    if rows.empty:
        lines.append("  слой 0, видимость в A: absent — страны нет в источнике; выводов нет")
    else:
        overall = rows[rows["year"] == ALL].iloc[0]
        lines.append(
            f"  слой 0, видимость в A: {overall['visibility']} "
            f"({overall['present_days']} из {overall['days']} дней, {overall['share']:.1%})"
        )
        for _, row in rows[rows["year"] != ALL].iterrows():
            lines.append(f"    {row['year']}: {row['visibility']} ({row['share']:.1%})")
    if b_day is None:
        lines.append("  источник B: снимков нет")
    else:
        state = "собран" if code in b_codes else "не собран"
        lines.append(f"  источник B: {state} (последний снимок {b_day})")
    for number, title in LAYERS:
        lines.append(f"  слой {number}, {title}: {NO_SOURCE}")
    return "\n".join(lines)


def render_language_node(code: str, c_day: date | None, c_projects: set[str]) -> str:
    project = f"{code}.wikipedia"
    lines = [
        f"Языковой узел {code} ({LANGUAGE_NODES[code]})",
        "  единица анализа — язык: в разделе смешаны страны; вывод о мембране, доступе, культуре или "
        "резонансе страны из узла не делается (ADR-0007 П2)",
    ]
    if c_day is None:
        lines.append("  источник C: снимков нет")
    else:
        state = "собран" if project in c_projects else "не собран"
        lines.append(f"  источник C, {project}: {state} (последний снимок {c_day})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from collect.config import read_env

    ap = argparse.ArgumentParser(description="Карточка страны или языкового узла")
    ap.add_argument("code", help="ISO-код страны (DE) или код языкового узла (ru)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    if args.code in LANGUAGE_NODES:
        c_day, projects = snapshot_values(data_dir, SOURCE_C, "project")
        sys.stdout.write(render_language_node(args.code, c_day, projects) + "\n")
        return 0
    path = output_path(data_dir)
    if not path.is_file():
        sys.stdout.write(f"нет {path}: сначала python -m countries.visibility\n")
        return 1
    b_day, b_codes = snapshot_values(data_dir, SOURCE_B, "country_code")
    card = render_country(args.code.upper(), pd.read_parquet(path), b_day, b_codes)
    sys.stdout.write(card + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
