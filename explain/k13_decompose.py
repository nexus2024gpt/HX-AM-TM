"""Разложение вклада внутренних мер К13: прирост каждой меры сверх базы, внешних и остальных внутренних (уровень 3).

    python -m explain.k13_decompose            # θ = 90: по выборке `explain.world_sample` (без пересчёта панели)

Выборка, деление по времени и база — как в `explain.world_sample` (2023 — частоты, 2024 — подгонка, 2025 — проверка).
Для каждой меры M ∈ {I1, I2, I3, I4, I5}: прирост информации `measure.info_gain` от M сверх базы + внешних + всех
остальных внутренних. Сумма таких приростов не равна общему (меры связаны), но порядок показывает, на чём держится
внутренний вклад. Записи — журнал проверок, `razvedka-02`, уровень 3 (описание, не вывод).

@invariant: читает только сохранённую выборку; исход — только в `y`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from collect.config import read_env
from explain import world_sample as ws
from measure import harness

MEASURES = {
    "I1": ("i1_lift",),
    "I2": ("i2_own", "i2_neighbor"),
    "I3": ("i3_dated", "i3_event"),
    "I4": ("i4",),
    "I5": ("i5_share",),
}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta", type=int, default=90)
    ap.add_argument("--no-journal", action="store_true")
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    table = pd.read_parquet(ws.sample_path(data_dir, args.theta))
    table["role"] = ws.role(table)
    used = table[table["role"] != "feature"]
    for name, cols in MEASURES.items():
        others = tuple(c for m, cs in MEASURES.items() if m != name for c in cs)
        est = harness.get("info_gain").measure(ws.gain_data(table, cols, ws.EXT_COLS + others))
        label = f"{name} сверх базы, внешних и остальных внутренних (К13)"
        sys.stdout.write(
            f"{label}: {est.value:.2e} бит/строку [{est.ci_low:.2e}; {est.ci_high:.2e}]\n"
        )
        if not args.no_journal:
            ws.record(est, label, args.theta, len(used), int(used["y"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
