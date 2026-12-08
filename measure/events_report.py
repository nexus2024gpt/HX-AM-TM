"""Сводка по событиям для отчёта: итоги по порогам, месячные диапазоны, дни-выбросы (протокол: «число событий по стране и месяцу — в отчёт»).

    python -m measure.events_report --out experiments/0001-sobytiya-svodka.md

Числа считает код (TM-2). Резкий скачок числа событий — признак дефекта правила присутствия или
данных, а не открытия, поэтому сводка отдельно перечисляет **дни-выбросы** (число событий > 2,5 ×
скользящая медиана за 28 дней) и для каждого показывает долю подтверждённых событий: у шума эта
доля ниже обычной, и правило S1 его гасит. Читает только `derived/events`.

@invariant: события только читаются; пишется один markdown-файл
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import Settings
from measure import events as ev

#: Во сколько раз число событий в день должно превысить скользящую медиану, чтобы день считался выбросом.
OUTLIER_RATIO = 2.5


def load_events(data_dir: Path, key: str) -> pd.DataFrame:
    files = sorted(ev.theta_dir(data_dir, key).glob("month=*.parquet"))
    frames = [pd.read_parquet(f, columns=["country_code", "day", "confirmed_day"]) for f in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fmt(n: float) -> str:
    return f"{int(n):,}".replace(",", " ")


def summary_markdown(data_dir: Path, keys: list[str]) -> str:
    out = [
        "## Итоги по порогам",
        "",
        "| θ | кандидатов S0 | подтверждено S1 | доля S1 |",
        "|---|---|---|---|",
    ]
    ev90 = None
    for key in keys:
        events = load_events(data_dir, key)
        if events.empty:
            continue
        if key == "90":
            ev90 = events
        s1 = int(events["confirmed_day"].notna().sum())
        out.append(f"| {key} | {fmt(len(events))} | {fmt(s1)} | {s1 / len(events):.1%} |")
    if ev90 is None:
        return "\n".join(out)

    ev90["month"] = ev90["day"].dt.strftime("%Y-%m")
    confirmed = ev90[ev90["confirmed_day"].notna()]
    s0 = ev90.groupby(["month", "country_code"]).size().unstack(fill_value=0)
    s1 = confirmed.groupby(["month", "country_code"]).size().unstack(fill_value=0)
    out += ["", "## События в месяц по странам, θ = 90 (медиана · минимум – максимум)", "",
            "Первый месяц страны (окно присутствия копится) в диапазон не входит.", "",
            "| страна | S0 | S1 |", "|---|---|---|"]  # fmt: skip
    for cc in s0.columns:
        a, b = s0[cc][s0[cc] > 0].iloc[1:], s1[cc][s1[cc] > 0].iloc[1:]
        out.append(
            f"| {cc} | {fmt(a.median())} · {fmt(a.min())} – {fmt(a.max())} | "
            f"{fmt(b.median())} · {fmt(b.min())} – {fmt(b.max())} |"
        )

    daily = ev90.groupby(["day", "country_code"]).size().unstack(fill_value=0).astype(float)
    conf_daily = confirmed.groupby(["day", "country_code"]).size().unstack(fill_value=0)
    med = daily.rolling(28, min_periods=14, center=True).median().replace(0, np.nan)
    ratio = daily / med
    out += ["", f"## Дни-выбросы S0 (θ = 90): событий > {OUTLIER_RATIO} × скользящая медиана за 28 дней", "",
            "| страна | день | событий | во сколько раз выше | S1/S0 в этот день | S1/S0 обычно |",
            "|---|---|---|---|---|---|"]  # fmt: skip
    for cc in daily.columns:
        usual = float(conf_daily[cc].sum() / daily[cc].sum())
        for day, r in ratio[cc][ratio[cc] > OUTLIER_RATIO].dropna().items():
            share = float(conf_daily.at[day, cc]) / float(daily.at[day, cc])
            out.append(
                f"| {cc} | {day.date()} | {fmt(daily.at[day, cc])} | {r:.1f} | {share:.0%} | {usual:.0%} |"
            )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Сводка по событиям протокола 0001")
    ap.add_argument("--out", required=True, help="markdown-файл для записи")
    args = ap.parse_args(argv)
    keys = [str(t) for t in ev.ABSOLUTE_THETAS] + ["rel90"]
    text = summary_markdown(Settings.load().data_dir, keys)
    Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(f"записано {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
