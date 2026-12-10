"""Карточка графа стран: сводка или узел (концепция §10; описательно, уровень 3).

    python -m graph.card                  # сводка: узлы, рёбра, плотность при пороге числа переходов
    python -m graph.card DE               # узел: главные исходящие и входящие рёбра
    python -m graph.card DE --min-n 50 --theta 200

Каждая карточка напоминает: ребро — описание, а не коридор (К1).

@invariant: только чтение
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

from collect.config import read_env
from countries.visibility import ALL, output_path
from graph.build import graph_dir, to_networkx

NOTE = "описательно: ребро — не коридор; коридор — только К1 с нулевой моделью (ADR-0007 П5, уровень 3)"
TOP = 10


def render_summary(g: nx.DiGraph, min_n: int) -> str:
    with_edges = [n for n in g.nodes if g.degree(n) > 0]
    return "\n".join(
        [
            f"Граф стран: узлов {g.number_of_nodes()}, с рёбрами {len(with_edges)}, "
            f"рёбер с n ≥ {min_n}: {g.number_of_edges()}, плотность {nx.density(g):.3f}",
            f"  {NOTE}",
        ]
    )


def render_node(g: nx.DiGraph, code: str, min_n: int) -> str:
    if code not in g:
        return f"{code}: узла нет в графе (страна вне охвата)"
    lines = [
        f"Узел {code} ({g.nodes[code].get('visibility', '?')}), рёбра с n ≥ {min_n}",
        f"  {NOTE}",
    ]
    for title, items in (
        ("исходящие", [(b, d) for _, b, d in g.out_edges(code, data=True)]),
        ("входящие", [(a, d) for a, _, d in g.in_edges(code, data=True)]),
    ):
        lines.append(f"  {title}:")
        for other, d in sorted(items, key=lambda x: -x[1]["n"])[:TOP]:
            lines.append(
                f"    {other}: переходов {d['n']}, лаг медиана {d['tau_median']:.0f} дн., "
                f"доля {d['share']:.2%}"
            )
        if not items:
            lines.append("    нет")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Карточка графа стран")
    ap.add_argument("code", nargs="?")
    ap.add_argument("--theta", type=int, default=90)
    ap.add_argument("--min-n", type=int, default=30, help="порог числа переходов для ребра")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    path = graph_dir(data_dir, args.theta) / "edges.parquet"
    if not path.is_file():
        sys.stdout.write(f"нет {path}: сначала python -m graph.build --theta {args.theta}\n")
        return 1
    vis = pd.read_parquet(output_path(data_dir))
    vis = vis[(vis["year"] == ALL) & vis["visibility"].isin(["full", "partial"])]
    g = to_networkx(
        pd.read_parquet(path),
        dict(zip(vis["country_code"], vis["visibility"], strict=True)),
        args.min_n,
    )
    text = (
        render_node(g, args.code.upper(), args.min_n)
        if args.code
        else render_summary(g, args.min_n)
    )
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
