"""Сводка по выборке для отчёта: размеры, частота цели на обучении, дрейф, дни-всплески (протокол 0001, шаг 5).

    python -m explain.sample_report --out experiments/0001-vyborka.md

Числа считает код (TM-2). **Отложенный период (split = test) здесь не оценивается**: по протоколу он
открывается один раз, поэтому для него приводится только число строк; частота цели, AUC и любые другие
меры считаются на `split = train`. Читает только `derived/samples`.

@invariant: на строках проверки (test) не считается ничего, кроме их числа
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from collect.config import Settings
from explain import features as ft
from measure import events as ev

KEYS = [str(t) for t in ev.ABSOLUTE_THETAS] + ["rel90"]
#: День считается всплеском, если частота цели в его строках выше медианы по дням в столько раз.
SPIKE_RATIO = 2.5
#: И если в нём достаточно строк, чтобы частота что-то значила.
SPIKE_MIN_ROWS = 1000


def fmt(n: float) -> str:
    return f"{int(n):,}".replace(",", " ")


def load(data_dir: Path, key: str) -> pd.DataFrame | None:
    path = ft.samples_dir(data_dir) / f"theta={key}.parquet"
    return pd.read_parquet(path) if path.is_file() else None


def summary_markdown(samples: dict[str, pd.DataFrame]) -> str:
    if not samples:
        return "## Размеры\n\nВыборка не построена."
    out = ["## Размеры и частота цели (y считается только на обучении)", "",
           "| θ | строк всего | обучение: строк | обучение: y | проверка: строк (y не смотрим) |",
           "|---|---|---|---|---|"]  # fmt: skip
    for key, s in samples.items():
        tr, te = s[s["split"] == "train"], s[s["split"] == "test"]
        out.append(
            f"| {key} | {fmt(len(s))} | {fmt(len(tr))} | {tr['y'].mean():.2%} | {fmt(len(te))} |"
        )

    ref = samples.get("90", next(iter(samples.values())))
    tr = ref[ref["split"] == "train"]
    month = tr["t0"].dt.strftime("%Y-%m")
    by_month = tr.groupby(month).agg(rows=("y", "size"), y=("y", "mean"))
    out += ["", "## Дрейф частоты цели на обучении, θ = 90 (по месяцам t0)", "",
            "| месяц | строк | y |", "|---|---|---|"]  # fmt: skip
    out += [f"| {m} | {fmt(r['rows'])} | {r['y']:.2%} |" for m, r in by_month.iterrows()]

    day = tr.groupby("t0").agg(rows=("y", "size"), y=("y", "mean"), pos=("y", "sum"))
    base = day["y"].median()
    spikes = day[(day["y"] > SPIKE_RATIO * base) & (day["rows"] >= SPIKE_MIN_ROWS)]
    out += ["", f"## Дни-всплески цели на обучении (θ = 90): y > {SPIKE_RATIO} × медианы по дням ({base:.2%}), строк ≥ {SPIKE_MIN_ROWS}", "",
            "| t0 | строк | y | положительных |", "|---|---|---|---|"]  # fmt: skip
    out += [
        f"| {d.date()} | {fmt(r['rows'])} | {r['y']:.2%} | {fmt(r['pos'])} |"
        for d, r in spikes.iterrows()
    ]

    out += ["", "## Частота цели на обучении по группам, θ = 90", "",
            "| группа | значение | строк | y |", "|---|---|---|---|"]  # fmt: skip
    for title, col in (("страна цели B", "b"), ("страна первого события A", "a")):
        for v, g in tr.groupby(col):
            out.append(f"| {title} | {v} | {fmt(len(g))} | {g['y'].mean():.2%} |")
    for v, g in tr.groupby(tr["n_origin"].clip(upper=3)):
        label = "3 и больше" if v == 3 else str(v)
        out.append(f"| число стран-источников | {label} | {fmt(len(g))} | {g['y'].mean():.2%} |")
    out += ["", f"Строк без истории коридора (`corr_n = 0`) на обучении: {(tr['corr_n'] == 0).mean():.1%}.",
            f"Пропусков в числовых признаках на обучении: "
            f"{int(tr[['log_views_d', 'log_views_T', 'growth', 'n_projects_d', 'corr_p', 'corr_n', 'corr_tau_mean']].isna().sum().sum())}."]  # fmt: skip
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Сводка по выборке протокола 0001")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    samples = {k: s for k in KEYS if (s := load(data_dir, k)) is not None}
    Path(args.out).write_text(summary_markdown(samples) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(f"записано {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
