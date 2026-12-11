"""Карточка тренда одной командой: эпизоды явления и его события по странам (концепция §12, этап 2).

    python -m trends.card Q123456
    python -m trends.card Q123456 --theta 200

Показывает каждый эпизод: старт (страны, сила, день подтверждения), пропуски наблюдения в окне тишины, и
события по странам с лагом от старта, подтверждением и признаком общего события. Название и класс явления —
по ключу в Wikidata (ссылка): в снимках названий нет, категории — этап 3.

@invariant: только чтение
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from collect.config import read_env
from trends.registry import registry_path
from world import scope


def events_for(data_dir: Path, theta: int, qid: str) -> pd.DataFrame:
    root = scope.world_dir(data_dir) / "events" / f"theta={theta}"
    files = sorted(root.glob("month=*.parquet"))
    frames = [pd.read_parquet(f, filters=[("qid", "==", qid)]) for f in files]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def render(qid: str, theta: int, episodes: pd.DataFrame, events: pd.DataFrame) -> str:
    lines = [f"Явление {qid} (θ = {theta}) — https://www.wikidata.org/wiki/{qid}"]
    if events.empty:
        lines.append("  событий в окне 06.02.2023 – 31.12.2025 нет")
        return "\n".join(lines)
    outside = events[events["episode_start"].isna()]
    if len(outside):
        lines.append(
            f"  событий вне эпизодов: {len(outside)} (явление было на виду раньше — не новое явление)"
        )
    for _, ep in episodes.iterrows():
        t0 = "не подтверждён" if pd.isna(ep["t0"]) else f"подтверждён {ep['t0']:%d.%m.%Y}"
        lines.append(
            f"  эпизод с {ep['episode_start']:%d.%m.%Y}: старт {ep['t0_countries']} "
            f"(сила {int(ep['t0_views_max'])}, {t0}); пропуски в окне тишины — "
            f"до {ep['t0_silence_missing_max']} дн."
        )
        lines.append(
            f"    за 14 дней: {ep['out_countries_14'] or 'никуда'}; всего стран: {ep['out_n_countries_all']}"
        )
        own = events[events["episode_start"] == ep["episode_start"]].sort_values("day")
        for _, e in own.iterrows():
            lag = (e["day"] - ep["episode_start"]).days
            flags = ("S1" if pd.notna(e["confirmed_day"]) else "S0") + (
                ", общее" if e["common_s1"] else ""
            )
            lines.append(f"      {e['country_code']}  {e['day']:%d.%m.%Y}  +{lag} дн.  {flags}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Карточка тренда")
    ap.add_argument("qid")
    ap.add_argument("--theta", type=int, default=90)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    path = registry_path(data_dir, args.theta)
    if not path.is_file():
        sys.stdout.write(f"нет {path}: сначала python -m trends.registry --theta {args.theta}\n")
        return 1
    episodes = pd.read_parquet(path, filters=[("qid", "==", args.qid)])
    sys.stdout.write(
        render(args.qid, args.theta, episodes, events_for(data_dir, args.theta, args.qid)) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
