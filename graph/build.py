"""Переходы и рёбра графа стран по событиям среды (концепция §2, §10; описательно).

    python -m graph.build                # θ = 90
    python -m graph.build --theta 200

**Переход A → B** — подтверждённое (S1), не общее событие явления в B через 1–14 дней после такого же события
в A **внутри одного эпизода нового явления** (`world.events`). Эпизод отсекает давно известные явления,
которые снова всплывают по своим причинам. Одновременные события (< 24 ч) — общие, не переходы.

**Ребро A → B** — число переходов `n`, медиана и среднее лага, `share` — доля событий A (S1, не общих, в
эпизодах), за которыми последовал переход в B. Узлы несут класс видимости.

Результат — `derived/world/graph/theta=<θ>/transitions.parquet` и `edges.parquet`.

@invariant: ребро — описание; утверждение «коридор» требует К1 с нулевой моделью
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

from collect.config import read_env
from world import events as wev
from world import scope

MAX_LAG = 14
COLUMNS = ["qid", "country_code", "day", "confirmed_day", "common_s1", "episode_start"]


def graph_dir(data_dir: Path, theta: int) -> Path:
    return scope.world_dir(data_dir) / "graph" / f"theta={theta}"


def select(events: pd.DataFrame) -> pd.DataFrame:
    """События для переходов: в эпизоде, подтверждённые, не общие."""
    keep = events["episode_start"].notna() & events["confirmed_day"].notna() & ~events["common_s1"]
    return events.loc[keep, ["qid", "episode_start", "country_code", "day"]].reset_index(drop=True)


def transitions(events: pd.DataFrame) -> pd.DataFrame:
    """Пары событий одного эпизода в разных странах с лагом 1–14 дней: qid, episode_start, a, b, tau."""
    sel = select(events)
    pairs = sel.merge(sel, on=["qid", "episode_start"], suffixes=("_a", "_b"))
    pairs = pairs[pairs["country_code_a"] != pairs["country_code_b"]]
    tau = (pairs["day_b"] - pairs["day_a"]).dt.days
    pairs = pairs[(tau >= 1) & (tau <= MAX_LAG)].assign(tau=tau)
    out = pairs.rename(columns={"country_code_a": "a", "country_code_b": "b"})
    return out[["qid", "episode_start", "a", "b", "day_a", "day_b", "tau"]].reset_index(drop=True)


def edges(trans: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Рёбра: число переходов, лаги, доля событий источника с переходом."""
    base = select(events).groupby("country_code").size().rename("n_a_events")
    out = (
        trans.groupby(["a", "b"])["tau"]
        .agg(n="size", tau_median="median", tau_mean="mean")
        .reset_index()
    )
    out = out.join(base, on="a")
    out["share"] = out["n"] / out["n_a_events"]
    return out.sort_values("n", ascending=False, ignore_index=True)


def to_networkx(
    edge_table: pd.DataFrame, visibility: dict[str, str] | None = None, min_n: int = 1
) -> nx.DiGraph:
    """Направленный граф: рёбра с n ≥ min_n, атрибуты ребра — из таблицы, узла — класс видимости."""
    g = nx.DiGraph()
    for code, cls in (visibility or {}).items():
        g.add_node(code, visibility=cls)
    for row in edge_table[edge_table["n"] >= min_n].itertuples(index=False):
        g.add_edge(
            row.a, row.b, n=int(row.n), tau_median=float(row.tau_median), share=float(row.share)
        )
    return g


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Переходы и рёбра графа стран")
    ap.add_argument("--theta", type=int, default=90)
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    events = wev.load_events(data_dir, args.theta, COLUMNS)
    trans = transitions(events)
    table = edges(trans, events)
    out = graph_dir(data_dir, args.theta)
    out.mkdir(parents=True, exist_ok=True)
    trans.to_parquet(out / "transitions.parquet", index=False)
    table.to_parquet(out / "edges.parquet", index=False)
    sys.stdout.write(f"{out}: переходов {len(trans)}, рёбер {len(table)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
