"""Сводка по выборке обучения протокола 0002 для отчёта (только обучение; отложенный период не читается).

    python -m p0002.sample_report --out experiments/0002-vyborka.md

Числа считает код (TM-2): размеры выборки и число эпизодов по порогам, повторные эпизоды, частота цели по
месяцам t0, по стране цели и по числу стран-источников, размеры стран. Читает только
`derived/p0002/samples/theta=<θ>_train.parquet` — файлов отложенного периода здесь нет.

@invariant: читаются только выборки обучения
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from collect.config import Settings
from p0002 import bounds as bd
from p0002 import sample as sp


def fmt(n: float) -> str:
    return f"{int(n):,}".replace(",", " ")


def load(data_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for key in bd.KEYS:
        path = sp.samples_dir(data_dir) / f"theta={key}_train.parquet"
        if path.is_file():
            out[key] = pd.read_parquet(path)
    return out


def summary_markdown(samples: dict[str, pd.DataFrame]) -> str:
    if not samples:
        return "Выборка обучения не построена."
    out = ["## Размеры (обучение)", "",
           "| θ | строк | эпизодов | явлений | доля повторных эпизодов | y | t0 |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, s in samples.items():
        ep = s[["qid", "d"]].drop_duplicates()
        n_q = ep["qid"].nunique()
        repeat = 1 - n_q / len(ep)
        out.append(f"| {key} | {fmt(len(s))} | {fmt(len(ep))} | {fmt(n_q)} | {repeat:.1%} | {s['y'].mean():.2%} | "
                   f"{s['t0'].min():%d.%m.%Y} – {s['t0'].max():%d.%m.%Y} |")  # fmt: skip

    ref = samples.get("90", next(iter(samples.values())))
    by_month = ref.groupby(ref["t0"].dt.strftime("%Y-%m")).agg(rows=("y", "size"), y=("y", "mean"))
    out += [
        "",
        "## Частота цели по месяцам t0, θ = 90",
        "",
        "| месяц | строк | y |",
        "|---|---|---|",
    ]
    out += [f"| {m} | {fmt(r['rows'])} | {r['y']:.2%} |" for m, r in by_month.iterrows()]
    recent = ref[ref["t0"] >= pd.Timestamp(bd.RECENT_FIRST)]
    out += ["", f"Последние 180 дней обучения (t0 {bd.RECENT_FIRST:%d.%m.%Y} – {bd.TRAIN_T0_LAST:%d.%m.%Y}): "
            f"строк {fmt(len(recent))}, y = {recent['y'].mean():.2%} — по ним считаются δ, б1, б2, б4."]  # fmt: skip

    out += [
        "",
        "## Частота цели по группам, θ = 90",
        "",
        "| группа | значение | строк | y |",
        "|---|---|---|---|",
    ]
    for title, col in (("страна цели B", "b"), ("страна-источник A", "a")):
        for v, g in ref.groupby(col):
            out.append(f"| {title} | {v} | {fmt(len(g))} | {g['y'].mean():.2%} |")
    for v, g in ref.groupby(ref["n_origin"].clip(upper=3)):
        out.append(
            f"| число стран-источников | {'3 и больше' if v == 3 else v} | {fmt(len(g))} | {g['y'].mean():.2%} |"
        )

    sizes = ref.groupby("b")["log_size_b"].agg(["min", "median", "max"])
    out += ["", "## Размер страны B (log(1 + строк в день), 28 дней до t0), θ = 90", "",
            "| B | мин | медиана | макс |", "|---|---|---|---|"]  # fmt: skip
    out += [
        f"| {b} | {r['min']:.2f} | {r['median']:.2f} | {r['max']:.2f} |"
        for b, r in sizes.iterrows()
    ]
    na = int(ref[["log_size_a", "log_size_b"]].isna().sum().sum())
    out += [
        "",
        f"Пропусков в размерах стран: {na}. Строк без истории коридора (`corr_n = 0`): {(ref['corr_n'] == 0).mean():.1%}.",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Сводка по выборке обучения 0002")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    text = summary_markdown(load(Settings.load().data_dir))
    Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(f"записано {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
