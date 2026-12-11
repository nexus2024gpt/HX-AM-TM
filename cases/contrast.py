"""Контрастный разбор случаев: чем страны, куда тренд пришёл, отличаются от стран, куда не пришёл (ADR-0004 §5 п. 2–4; уровень 3).

    python -m cases.contrast            # θ = 90: derived/cases/contrast_theta=<θ>.parquet и черновик каталога паттернов

Случай — эпизод из базы случаев (`cases.select`) типа «широкая»: только у него за 14 дней есть и страны, куда явление
пришло, и страны, куда не пришло (у «локальной» пришедших нет, у «запоздалой» пришедшие — после 14 дней, их нет в
реестре). Цели — те же, что в `explain.world_sample`: 45 видимых стран, не страны старта, наблюдаемые 14 дней после t0.

Признаки цели — из `explain.world_sample`: внешние (`ext_language`, `ext_contig`, `ext_corridor`) и внутренние (`i2_own`,
`i2_neighbor`, `i4`, `i1_lift`). Для каждого случая и признака — знак разности средних «пришла − не пришла»: `+`, `−` или
`0`. **Каталог паттернов (черновик)** — по категории и признаку: число случаев «за» (+) и «против» (−) и двусторонний
биномиальный p (знаковый критерий, ничьи не в счёт). Это описание на обучении: паттерн — гипотеза для протокола, а не
вывод; поправка на множественность — в протоколе (ADR-0007 П5).

Частоты коридоров берутся из периода частот `explain.world_sample` (2023): случаи 2023 года видят свои же исходы в
`ext_corridor` — для 2023 признак коридора в разборе помечен.

@invariant: исход используется только для деления «пришла / не пришла», не как признак
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from cases import select as cs
from collect.config import read_env
from countries import language_profile as lp
from countries import links as cl
from explain import world_sample as ws
from trends import wikidata as wd
from world import events as wev
from world import scope

FEATURES = ("ext_language", "ext_contig", "ext_corridor", "i2_own", "i2_neighbor", "i4", "i1_lift")


def contrast_path(data_dir: Path, theta: int) -> Path:
    return data_dir / "derived" / "cases" / f"contrast_theta={theta}.parquet"


def signs(rows: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> pd.DataFrame:
    """По случаю (qid, t0) и признаку — знак разности средних «пришла − не пришла»."""
    out = []
    for (qid, t0), g in rows.groupby(["qid", "t0"], sort=False):
        hit, miss = g[g["y"] == 1], g[g["y"] == 0]
        if hit.empty or miss.empty:
            continue
        rec = {
            "qid": qid,
            "t0": t0,
            "category": g["category"].iloc[0],
            "n_hit": len(hit),
            "n_miss": len(miss),
        }
        for f in features:
            rec[f] = int(np.sign(hit[f].mean() - miss[f].mean()))
        out.append(rec)
    return pd.DataFrame(out)


def catalog(sg: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> pd.DataFrame:
    rows = []
    for (cat), g in sg.groupby("category"):
        for f in features:
            plus, minus = int((g[f] > 0).sum()), int((g[f] < 0).sum())
            p = binomtest(plus, plus + minus).pvalue if plus + minus else float("nan")
            rows.append(
                {
                    "category": cat,
                    "feature": f,
                    "cases": len(g),
                    "за": plus,
                    "против": minus,
                    "p": p,
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta", type=int, default=90)
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    cases = pd.read_parquet(cs.cases_path(data_dir, args.theta))
    wide = cases[cases["case_type"] == "широкая"]
    targets = scope.countries(data_dir, ("full",))
    ahead = ws.observed_ahead(wev.presence_wide(data_dir, targets))
    rows = ws.rows(wide, targets, ahead).merge(wide[["qid", "t0", "category"]], on=["qid", "t0"])
    links = pd.read_parquet(cl.links_path(data_dir))
    neigh = cl.neighbors(links)
    claims = pd.read_parquet(
        wd.wikidata_dir(data_dir) / "claims.parquet", filters=[("prop", "in", ws.LINK_PROPS)]
    )
    lang = lp.closeness(pd.read_parquet(lp.profile_path(data_dir)))
    # частоты коридоров — из выборки пробы К13 (период частот 2023), теми же правилами
    sample = pd.read_parquet(
        ws.sample_path(data_dir, args.theta), columns=["t0", "t0_countries", "target", "y"]
    )
    rates = ws.corridor_rates(sample)
    rows = ws.add_external(
        ws.add_i2(rows, claims, cl.country_qids(links), neigh), neigh, lang, rates
    )
    cats = pd.read_parquet(
        ws.categories_path(data_dir, args.theta), columns=["qid", "episode_start", "category"]
    )
    rows = ws.add_i1_i4(rows.drop(columns="category"), cats, data_dir, targets).merge(
        wide[["qid", "t0", "category"]], on=["qid", "t0"]
    )
    sg = signs(rows)
    path = contrast_path(data_dir, args.theta)
    sg.to_parquet(path, index=False)
    cat = catalog(sg)
    total = catalog(sg.assign(category="все категории"))
    sys.stdout.write(
        f"{path}: случаев {len(sg)}\nвсе категории:\n{total.round(4).to_string(index=False)}\n"
    )
    strong = cat[(cat["p"] < 0.01)].sort_values("p")
    sys.stdout.write(
        f"клетки категория × признак с p < 0,01 (до поправки):\n{strong.round(4).to_string(index=False)}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
