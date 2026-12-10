"""Пары «событие источника → страна-цель» и ядро лагов по каждой паре — описание миграций (Ц1, К3, К4; уровень 3).

    python -m graph.pairs --theta 200        # derived/world/graph/theta=<θ>/kernels.parquet и запись в журнал проверок

**Источник** — подтверждённое (S1), не общее событие эпизода нового явления в стране A. **Цель** B: день первого
подтверждённого события того же эпизода в B. Лаг τ = день B − день A: 1–14 — появление в окне; больше 14 или
нет события — «не появилось» (0); τ ≤ 0 — B уже была охвачена раньше или одновременно, такая пара не входит.
Пара входит, только если B присутствовала в день события A (наблюдаема, TM-5).

По счётчикам лагов каждой пары — измеритель `lag_kernel`: фон μ, передача α, затухание β, медиана лага, доля
передачи. Интервал бутстрепом по неделям — для пар с числом появлений в окне не меньше `MIN_BOOT`. Модель
попарная: появление в B, вызванное третьей страной, она приписывает фону или паре — это ограничение описания,
а не вывод о коридоре (коридор — К1 с нулевой моделью, ADR-0007 П5).

Каждая подогнанная пара — запись в журнале проверок: уровень 3, семейство `explore`, протокол `razvedka-01`.

@invariant: только данные обучения (окно `world.scope`); результат — описание, не утверждение
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import read_env
from graph.build import graph_dir
from measure import lag_kernel as lk
from world import events as wev
from world import scope

HORIZON = lk.HORIZON
#: Пара подгоняется, если появлений в окне не меньше: ниже ядро из трёх параметров не определено.
MIN_FIT = 30
#: Интервал бутстрепом — для пар с появлениями не меньше: каждый повтор — новая подгонка.
MIN_BOOT = 200
COLUMNS = ["qid", "country_code", "day", "confirmed_day", "common_s1", "episode_start"]


def sources_and_targets(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(источники: qid, ep, A, day_a; первые подтверждённые появления: qid, ep, B, day_b)."""
    ev = events[events["episode_start"].notna() & events["confirmed_day"].notna()]
    src = ev.loc[~ev["common_s1"], ["qid", "episode_start", "country_code", "day"]]
    src = src.rename(columns={"country_code": "a", "day": "day_a"})
    first = ev.groupby(["qid", "episode_start", "country_code"], as_index=False)["day"].min()
    return src.reset_index(drop=True), first.rename(columns={"country_code": "b", "day": "day_b"})


def pair_lags(src_a: pd.DataFrame, first_b: pd.DataFrame, present_b: pd.Series) -> pd.DataFrame:
    """Лаги источников A для цели B: tau (0 — не появилось), неделя события A; пары с τ ≤ 0 и без наблюдения B — вне."""
    seen = present_b.reindex(pd.DatetimeIndex(src_a["day_a"])).fillna(False).to_numpy(dtype=bool)
    merged = src_a[seen].merge(first_b, on=["qid", "episode_start"], how="left")
    tau = (merged["day_b"] - merged["day_a"]).dt.days
    keep = tau.isna() | (tau >= 1)
    tau = tau[keep].fillna(0)
    tau = tau.where(tau <= HORIZON, 0).astype(int)
    week = merged.loc[keep, "day_a"].dt.to_period("W").astype(str)
    return pd.DataFrame({"tau": tau.to_numpy(), "week": week.to_numpy()})


def kernels(events: pd.DataFrame, present: pd.DataFrame) -> pd.DataFrame:
    src, first = sources_and_targets(events)
    present = present.copy()
    present.index = pd.DatetimeIndex(present.index).astype("datetime64[ns]")
    src["day_a"] = src["day_a"].astype("datetime64[ns]")
    first["day_b"] = first["day_b"].astype("datetime64[ns]")
    rows = []
    by_a = dict(tuple(src.groupby("a")))
    by_b = {b: g.drop(columns="b") for b, g in first.groupby("b")}
    for a, src_a in by_a.items():
        for b in present.columns:
            if b == a:
                continue
            lags = pair_lags(src_a, by_b.get(b, first.iloc[0:0].drop(columns="b")), present[b])
            hits = int((lags["tau"] > 0).sum())
            row = {"a": a, "b": b, "n_sources": len(lags), "n_hits": hits}
            if hits >= MIN_FIT:
                row |= lk.fit(lags["tau"].to_numpy())
                if hits >= MIN_BOOT:
                    est = lk.LagKernel().measure(
                        lk.LagData(lags["tau"].to_numpy(), lags["week"].to_numpy())
                    )
                    row |= {"alpha_low": est.ci_low, "alpha_high": est.ci_high}
            rows.append(row)
    return pd.DataFrame(rows)


def record(table: pd.DataFrame, theta: int) -> int:
    """Записать подогнанные пары в журнал проверок (уровень 3, разведка)."""
    from ledger import checks as ck
    from ledger.store import connect

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    fitted = table[table["alpha"].notna()] if "alpha" in table else table.iloc[0:0]
    with connect() as conn:
        for row in fitted.itertuples(index=False):
            ck.record(conn, ck.Check(
                protocol="razvedka-01", hypothesis=f"lag_kernel {row.a}->{row.b}", level="3", family="explore",
                dataset=f"A world θ{theta} 2023-02-06..2025-12-31", measure="alpha",
                outcome="described", code_sha=sha, estimate=float(row.alpha),
                ci_low=None if pd.isna(getattr(row, "alpha_low", np.nan)) else float(row.alpha_low),
                ci_high=None if pd.isna(getattr(row, "alpha_high", np.nan)) else float(row.alpha_high),
                note=f"mu={row.mu:.2e} beta={row.beta:.3f} median_lag={row.median_lag:.0f} hits={row.n_hits}",
            ))  # fmt: skip
        conn.commit()
    return len(fitted)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ядро лагов по парам стран (описание, уровень 3)")
    ap.add_argument("--theta", type=int, default=200)
    ap.add_argument("--no-journal", action="store_true", help="не писать в журнал проверок")
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    events = wev.load_events(data_dir, args.theta, COLUMNS)
    present = wev.presence_wide(data_dir, scope.countries(data_dir))
    table = kernels(events, present)
    out = graph_dir(data_dir, args.theta) / "kernels.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    n = 0 if args.no_journal else record(table, args.theta)
    fitted = int(table["alpha"].notna().sum()) if "alpha" in table else 0
    sys.stdout.write(f"{out}: пар {len(table)}, подогнано {fitted}, записано в журнал {n}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
