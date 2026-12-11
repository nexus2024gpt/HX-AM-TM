"""Языковой профиль страны: доли просмотров Википедии по языковым разделам — основа «общего языка» пары (ADR-0004 §2, 1.4).

    python -m countries.language_profile      # derived/countries/language_profile.parquet

ADR-0004, слой 1.4 «языковой барьер»: доля локального языка в потреблении Википедии — **наши данные**.
Источник — снимки A (`country_project_page`): у каждой строки страна, раздел и просмотры. Профиль страны —
доля её просмотров по разделам `*.wikipedia` за 2023 год (период частот разведки К13, `explain.world_sample`:
так признак не видит 2024–2025). Читается каждый `STEP`-й день: день недели сдвигается от снимка к снимку,
недельный перекос языков не копится.

**Почему не P37 Wikidata.** Официальные языки по P37 (замер 11.12.2026): у US нет английского, у UY нет ни
одного — для «общего языка» не годится. Потребление — то, на каком языке страна читает на самом деле.

Языковая близость пары — пересечение профилей `Σ_раздел min(доля_A, доля_B)` ∈ [0, 1]: 1 — одинаковое
потребление, 0 — ни одного общего раздела.

@invariant: читает A только через проверку замка; дни резерва и вне окна не читаются
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from lock.registry import SOURCE_A, check_range

FIRST = date(2023, 2, 6)
LAST = date(2023, 12, 31)
#: Шаг выборки дней: 5 — около 65 снимков за 2023 год, день недели сдвигается каждый раз (5 и 7 взаимно
#: просты); доли крупных разделов устойчивы до десятых процента уже на десятках дней.
STEP = 5


def profile_path(data_dir: Path) -> Path:
    return data_dir / "derived" / "countries" / "language_profile.parquet"


def build(data_dir: Path, first: date = FIRST, last: date = LAST, step: int = STEP) -> pd.DataFrame:
    check_range(data_dir, SOURCE_A, first, last)
    frames = []
    day = first
    while day <= last:
        path = wm.snapshot_path(data_dir, day)
        if path.is_file():
            df = pd.read_parquet(path, columns=["country_code", "project", "views"])
            df = df[df["project"].str.endswith(".wikipedia")]
            frames.append(df.groupby(["country_code", "project"], as_index=False)["views"].sum())
        day += timedelta(days=step)
    total = pd.concat(frames).groupby(["country_code", "project"], as_index=False)["views"].sum()
    total["share"] = total["views"] / total.groupby("country_code")["views"].transform("sum")
    return total[["country_code", "project", "share"]].sort_values(
        ["country_code", "share"], ascending=[True, False], ignore_index=True
    )


def closeness(profile: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Языковая близость всех пар стран: Σ min(доля_A, доля_B)."""
    wide = profile.pivot(index="country_code", columns="project", values="share").fillna(0.0)
    out = {}
    arr = wide.to_numpy()
    codes = list(wide.index)
    for i, a in enumerate(codes):
        mins = pd.DataFrame(arr).clip(upper=arr[i], axis=1).sum(axis=1).to_numpy()
        for j, b in enumerate(codes):
            if a != b:
                out[(a, b)] = float(mins[j])
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Settings.load().data_dir
    profile = build(data_dir)
    path = profile_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    wm.write_parquet_atomic(profile, path)
    top = profile.groupby("country_code").head(2)
    sys.stdout.write(f"{path}: стран {profile['country_code'].nunique()}\n")
    for cc in ("US", "CH", "BE", "IN", "AT", "MX", "IL", "SG"):
        rows = top[top["country_code"] == cc]
        sys.stdout.write(
            f"  {cc}: "
            + ", ".join(f"{p} {s:.0%}" for p, s in zip(rows["project"], rows["share"], strict=True))
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
