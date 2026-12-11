"""База случаев: эпизоды, отобранные правилом по типу исхода, поровну в каждой категории (ADR-0004 §5; концепция §12, этап 4).

    python -m cases.select              # θ = 90: derived/cases/theta=<θ>.parquet и счёт по типам × категориям

ADR-0004 §5 п. 1: «отбор — правилом, записанным заранее, а не „интересными примерами“». Правило — здесь, до отбора;
пороги — квантили данных обучения, не «на глаз» (TM-2). Источник — только A, 02.2023–12.2025 (уточнение ADR-0004 §5
от 11.12.2026: B 2021–2022 — набор подтверждения, не входит). Только эпизоды с подтверждённым стартом и категорией.

**Типы исхода**, определимые сейчас (реестр `trends.registry`: `out_n_countries_14` — стран за 1–14 дней сверх стран
старта, `out_n_countries_all` — стран за весь эпизод **включая страны старта**; «ушёл за старт» —
`out_n_countries_all − t0_n_countries`):
  - **широкая** — `out_n_countries_14 ≥ W`, W — 90-й процентиль `out_n_countries_14` среди эпизодов, ушедших хотя бы
    в одну страну за 14 дней (верхний дециль переходов);
  - **запоздалая** — за 14 дней ни одной страны (`out_n_countries_14 = 0`), но позже в эпизоде — хотя бы одна
    сверх стран старта;
  - **локальная** — ни одной страны сверх старта за весь эпизод, **при сильном старте**: просмотры старта не ниже медианы у
    ушедших эпизодов. Без этого условия «локальные» — почти всегда слабые старты, и контраст «пришёл / не пришёл»
    сравнивал бы силу старта, а не страны.

**Отложены** (типы ADR-0004 §5, которые сейчас не определить честно):
  - **региональная (одна зона)** — нужны зоны стран; M49 недоступен (BACKLOG «зоны»), регионы Всемирного банка грубы;
  - **остановленная мембраной** — в 45 видимых странах A мембраны нет: OONI — 0 подтверждённых блокировок Википедии
    за 2023–2025, IODA — короткие региональные сбои (больше всего — NG, BE, AT; замер 11.12.2026). Тип — для закрытых
    стран, видимых только как языковые узлы C (после сбора C);
  - **мутировавшая** — после этапа 5 (сигнатуры, ворота КМ1).

**Отбор поровну**: в каждой категории (кроме служебной) по каждому типу — `PER_CELL` случайных эпизодов (зерно 0), или
все, если их меньше; клетки с недобором видны в счёте.

@invariant: правило и пороги — до отбора; исход эпизода используется только для типа случая, не как признак прогноза
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import read_env
from trends.categories import SERVICE
from trends.registry import registry_path
from world import scope

#: 20 случаев на клетку «категория × тип»: 14 категорий × 3 типа = до 840 случаев — контрастный разбор по
#: слоям шаблона ещё выполним, а в клетке хватает «за» и «против» для каталога паттернов.
PER_CELL = 20
SEED = 0
WIDE_QUANTILE = 0.9
TYPES = ("широкая", "запоздалая", "локальная")


def cases_path(data_dir: Path, theta: int) -> Path:
    return data_dir / "derived" / "cases" / f"theta={theta}.parquet"


def thresholds(reg: pd.DataFrame) -> dict[str, float]:
    moved = reg[reg["out_n_countries_14"] > 0]
    return {
        "wide_min_countries": float(np.ceil(moved["out_n_countries_14"].quantile(WIDE_QUANTILE))),
        "local_min_views": float(moved["t0_views_max"].median()),
    }


def beyond_start(reg: pd.DataFrame) -> pd.Series:
    """Стран за эпизод сверх стран старта (`out_n_countries_all` считает и страны старта)."""
    return (reg["out_n_countries_all"] - reg["t0_n_countries"]).clip(lower=0)


def case_type(reg: pd.DataFrame, th: dict[str, float]) -> pd.Series:
    out = pd.Series(pd.NA, index=reg.index, dtype="string")
    later = beyond_start(reg)
    out[reg["out_n_countries_14"] >= th["wide_min_countries"]] = "широкая"
    out[(reg["out_n_countries_14"] == 0) & (later > 0)] = "запоздалая"
    local = (later == 0) & (reg["t0_views_max"] >= th["local_min_views"])
    out[local] = "локальная"
    return out


def select(table: pd.DataFrame, per_cell: int = PER_CELL, seed: int = SEED) -> pd.DataFrame:
    """Поровну на клетку «категория × тип»; случайно, зерно фиксировано."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, cell in table.dropna(subset=["case_type"]).groupby(["category", "case_type"], sort=True):
        k = min(per_cell, len(cell))
        parts.append(cell.iloc[np.sort(rng.choice(len(cell), size=k, replace=False))])
    return pd.concat(parts, ignore_index=True) if parts else table.iloc[0:0]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta", type=int, default=90)
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    reg = pd.read_parquet(registry_path(data_dir, args.theta))
    reg = reg[reg["t0"].notna()]
    cats = pd.read_parquet(
        scope.world_dir(data_dir) / "trends" / f"categories_theta={args.theta}.parquet",
        columns=["qid", "episode_start", "category"],
    )
    table = reg.merge(cats, on=["qid", "episode_start"], how="inner")
    table = table[table["category"].notna() & (table["category"] != SERVICE)].reset_index(drop=True)
    th = thresholds(table)
    table["case_type"] = case_type(table, th)
    chosen = select(table)
    path = cases_path(data_dir, args.theta)
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen.to_parquet(path, index=False)
    pool = table.groupby(["category", "case_type"]).size().unstack(fill_value=0)
    sys.stdout.write(
        f"{path}: случаев {len(chosen)}; пороги {th}\n"
        f"всего эпизодов по клеткам (из них отбирается до {PER_CELL}):\n{pool.to_string()}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
