"""Реестр эпизодов новых явлений по событиям среды (концепция §5.2; ADR-0007 П1).

    python -m trends.registry               # θ = 90
    python -m trends.registry --theta 200

Вход — события `world.events`. Эпизод — (qid, episode_start). Поля:
  - **на старте** (`t0_*`): страны старта (одна или общий старт), сила старта (наибольшие просмотры в день
    старта), `t0` — день подтверждения старта (S1; без подтверждения — пусто), пропуски наблюдения в окне
    тишины;
  - **исход** (`out_*`): страны, куда явление пришло за 1–14 дней (подтверждённые события, кроме стран
    старта), первый лаг, всего стран за эпизод, последний день события.

Результат — `derived/world/trends/theta=<θ>.parquet`.

@invariant: поле `out_*` не используется как вход прогноза — это исход
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from collect.config import read_env
from world import events as wev
from world import scope

MAX_LAG = 14
COLUMNS = [
    "qid", "country_code", "day", "views", "confirmed_day", "common_s1",
    "new_phenomenon", "episode_start", "silence_missing_max",
]  # fmt: skip


def registry_path(data_dir: Path, theta: int) -> Path:
    return scope.world_dir(data_dir) / "trends" / f"theta={theta}.parquet"


def build(events: pd.DataFrame) -> pd.DataFrame:
    """Таблица эпизодов из событий с полями `world.events`."""
    ev = events[events["episode_start"].notna()].copy()
    key = ["qid", "episode_start"]
    starts = ev[ev["new_phenomenon"]]
    known = starts.groupby(key).agg(
        t0_countries=("country_code", lambda s: ",".join(sorted(set(s)))),
        t0_n_countries=("country_code", "nunique"),
        t0_views_max=("views", "max"),
        t0=("confirmed_day", "min"),
        t0_silence_missing_max=("silence_missing_max", "max"),
    )
    known["t0_common_start"] = known["t0_n_countries"] >= 2

    s1 = ev[ev["confirmed_day"].notna()].copy()
    s1["lag"] = (s1["day"] - s1["episode_start"]).dt.days
    start_sets = known["t0_countries"].str.split(",")
    s1 = s1.join(start_sets.rename("start_set"), on=key)
    is_start = [c in st for c, st in zip(s1["country_code"], s1["start_set"], strict=True)]
    reach = s1[(s1["lag"] >= 1) & (s1["lag"] <= MAX_LAG) & ~pd.Series(is_start, index=s1.index)]
    reached = reach.groupby(key).agg(
        out_countries_14=("country_code", lambda s: ",".join(sorted(set(s)))),
        out_n_countries_14=("country_code", "nunique"),
        out_first_lag=("lag", "min"),
    )
    total = s1.groupby(key).agg(
        out_n_countries_all=("country_code", "nunique"), out_last_day=("day", "max")
    )
    table = known.join(reached).join(total)
    table["out_n_countries_14"] = table["out_n_countries_14"].fillna(0).astype(int)
    table["out_countries_14"] = table["out_countries_14"].fillna("")
    table["out_n_countries_all"] = table["out_n_countries_all"].fillna(0).astype(int)
    return table.reset_index().sort_values(key, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Реестр эпизодов новых явлений")
    ap.add_argument("--theta", type=int, default=90)
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    table = build(wev.load_events(data_dir, args.theta, COLUMNS))
    path = registry_path(data_dir, args.theta)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    moved = (table["out_n_countries_14"] > 0).mean() if len(table) else 0.0
    sys.stdout.write(
        f"{path}: эпизодов {len(table)}; общий старт {table['t0_common_start'].mean():.1%}; "
        f"подтверждён старт {table['t0'].notna().mean():.1%}; перешли за 14 дней {moved:.1%}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
