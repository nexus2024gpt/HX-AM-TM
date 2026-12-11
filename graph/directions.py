"""Направленность пар стран (К2) — описание на обучении A, уровень 3: по каждой паре, где ядро лагов есть в обе стороны.

    python -m graph.directions --theta 200     # derived/world/graph/theta=<θ>/directions.parquet и журнал проверок

Пара {A, B} входит, если в `kernels.parquet` (`graph.pairs`) подогнаны обе стороны (A → B и B → A). Для каждого
эпизода нового явления — день первого подтверждённого события в A и в B (нет — NaN), дни отсчитываются от начала
окна обучения (`world.scope`). Мера — `measure.direction`: (D − D_rev) / 2, D = α_AB − α_BA, D_rev — то же на
обращённом времени. Интервал — бутстреп по эпизодам.

Ограничение: присутствие стран по дням здесь не проверяется (в `graph.pairs` — проверяется); неравную
наблюдаемость частично снимает плацебо обращённого времени, но не целиком. Поэтому это описание, а не К2 с
нулевой моделью и повтором (ADR-0007 П5): записи — `razvedka-01`, семейство `explore`.

@invariant: только данные обучения (окно `world.scope`); результат — описание, не утверждение
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from collect.config import read_env
from graph import pairs as gp
from graph.build import graph_dir
from measure import direction as dr
from world import events as wev
from world import scope


def first_days(events: pd.DataFrame) -> pd.DataFrame:
    """Эпизоды × страны: день первого подтверждённого события (целое от начала окна), NaN — не было."""
    _, first = gp.sources_and_targets(events)
    start = pd.Timestamp(scope.WINDOW_FIRST)
    first["d"] = (pd.to_datetime(first["day_b"]) - start).dt.days
    return first.pivot_table(index=["qid", "episode_start"], columns="b", values="d", aggfunc="min")


def two_way_pairs(kernels: pd.DataFrame) -> list[tuple[str, str]]:
    fitted = kernels.dropna(subset=["alpha"])
    directed = set(zip(fitted["a"], fitted["b"], strict=True))
    return sorted((a, b) for a, b in directed if a < b and (b, a) in directed)


def directions(days: pd.DataFrame, pairs: list[tuple[str, str]], window: int) -> pd.DataFrame:
    rows = []
    measurer = dr.Direction()
    for a, b in pairs:
        both = days[[a, b]].dropna(how="all")
        est = measurer.measure(dr.PairDays(both[a].to_numpy(), both[b].to_numpy(), window))
        rows.append({"a": a, "b": b, "n_episodes": len(both), "score": est.value,
                     "low": est.ci_low, "high": est.ci_high})  # fmt: skip
    return pd.DataFrame(rows)


def record(table: pd.DataFrame, theta: int) -> int:
    from ledger import checks as ck
    from ledger.store import connect

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    with connect() as conn:
        for row in table.itertuples(index=False):
            ck.record(conn, ck.Check(
                protocol="razvedka-01", hypothesis=f"direction {row.a}<->{row.b}", level="3", family="explore",
                dataset=f"A world θ{theta} 2023-02-06..2025-12-31", measure="direction_score",
                outcome="described", code_sha=sha, estimate=float(row.score), ci_low=float(row.low),
                ci_high=float(row.high), note=f"эпизодов {row.n_episodes}; + — от {row.a} к {row.b}",
            ))  # fmt: skip
        conn.commit()
    return len(table)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta", type=int, default=200)
    ap.add_argument("--no-journal", action="store_true")
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    out_dir = graph_dir(data_dir, args.theta)
    pairs = two_way_pairs(pd.read_parquet(out_dir / "kernels.parquet"))
    days = first_days(wev.load_events(data_dir, args.theta, gp.COLUMNS))
    window = (pd.Timestamp(scope.WINDOW_LAST) - pd.Timestamp(scope.WINDOW_FIRST)).days + 1
    table = directions(days, pairs, window)
    table.to_parquet(out_dir / "directions.parquet", index=False)
    sig = table[(table["low"] > 0) | (table["high"] < 0)]
    n = 0 if args.no_journal else record(table, args.theta)
    sys.stdout.write(
        f"{out_dir / 'directions.parquet'}: пар {len(table)}, интервал не касается нуля {len(sig)}, "
        f"записано в журнал {n}\n{table.reindex(table['score'].abs().sort_values(ascending=False).index).head(15).round(4).to_string(index=False)}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
