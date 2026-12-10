"""Видимость стран в источнике A по годам: слой 0 шаблона страны (концепция §4.3; ADR-0007 §1).

    python -m countries.visibility      # пересобрать derived/countries/visibility.parquet и напечатать итог

Видимость — доля дней окна, в которые страна **присутствует** по правилам `measure.presence` (день
загружен, строк достаточно, порог публикации обычный). Классы (ADR-0007 §1, замер 10.12.2026):
  - `full` — ≥ 95 % дней: о стране делаются выводы;
  - `partial` — 50–95 %: с весами наблюдаемости;
  - `invisible` — < 50 %: выводов нет; страна может быть представлена только языковым узлом;
  - страны, которых в источнике нет вовсе, в таблицу не попадают — их класс `absent` в карточке.

Окно — 06.02.2023 – 31.12.2025: резерв 2026 года под печатью и не читается (`seal.registry`). Год `all` —
всё окно.

@invariant: дни после 31.12.2025 не читаются
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

from seal.registry import SOURCE_A, check_range

#: Пороги классов (ADR-0007 §1): 95 % — «почти каждый день», пропуски не меняют вывода;
#: 50 % — страна видна меньше половины дней, и выводы о ней держались бы на пропусках.
FULL, PARTIAL = 0.95, 0.50
WINDOW_FIRST, WINDOW_LAST = date(2023, 2, 6), date(2025, 12, 31)
ALL = "all"

#: Языковые узлы для невидимых стран (ADR-0007 П2): раздел Википедии, а не страна.
LANGUAGE_NODES: dict[str, str] = {
    "ru": "русский",
    "tr": "турецкий",
    "ar": "арабский",
    "fa": "персидский",
    "zh": "китайский",
    "es": "испанский",
    "pt": "португальский",
    "ja": "японский",
    "it": "итальянский",
}


def classify(share: float) -> str:
    if share >= FULL:
        return "full"
    if share >= PARTIAL:
        return "partial"
    return "invisible"


def build(presence: pd.DataFrame) -> pd.DataFrame:
    """Видимость по стране и году из таблицы присутствия (`day`, `country_code`, `present`)."""
    frame = presence[(presence["day"] >= pd.Timestamp(WINDOW_FIRST))]
    frame = frame[frame["day"] <= pd.Timestamp(WINDOW_LAST)]
    frame = frame.assign(year=frame["day"].dt.year.astype(str))
    parts = []
    for keys in (["country_code", "year"], ["country_code"]):
        grouped = frame.groupby(keys)["present"].agg(days="size", present_days="sum").reset_index()
        if "year" not in grouped:
            grouped["year"] = ALL
        parts.append(grouped)
    out = pd.concat(parts, ignore_index=True)
    out["present_days"] = out["present_days"].astype(int)
    out["share"] = out["present_days"] / out["days"]
    out["visibility"] = out["share"].map(classify)
    return out[["country_code", "year", "days", "present_days", "share", "visibility"]].sort_values(
        ["country_code", "year"], ignore_index=True
    )


def load_presence(data_dir: Path) -> pd.DataFrame:
    check_range(data_dir, SOURCE_A, WINDOW_FIRST, WINDOW_LAST)
    return pd.read_parquet(
        data_dir / "derived" / "presence.parquet",
        columns=["day", "country_code", "present"],
        filters=[("day", "<=", pd.Timestamp(WINDOW_LAST))],
    )


def output_path(data_dir: Path) -> Path:
    return data_dir / "derived" / "countries" / "visibility.parquet"


def main() -> int:
    from collect.config import read_env

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    table = build(load_presence(data_dir))
    path = output_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    overall = table[table["year"] == ALL]
    counts = overall["visibility"].value_counts()
    full = " ".join(sorted(overall.loc[overall["visibility"] == "full", "country_code"]))
    sys.stdout.write(
        f"{path}: стран {len(overall)}; full {counts.get('full', 0)}, partial "
        f"{counts.get('partial', 0)}, invisible {counts.get('invisible', 0)}\nfull: {full}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
