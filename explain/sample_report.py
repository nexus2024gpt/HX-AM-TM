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

import numpy as np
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


#: Граница «старых» и «новых» явлений по номеру QID (прокси возраста элемента Wikidata: чем больше номер,
#: тем позже создан; Q100 000 000 — примерно 2020 год, точного соответствия номера дате у нас нет).
#: **Зафиксирована 08.12.2026 до расчёта частоты цели** (ревью итога §6 п. 3); смотрелись только размеры групп.
OLD_QID_BOUNDARY = 100_000_000
#: Вторая граница, **по дате**: номер QID, до которого элементы Wikidata созданы до начала данных (06.02.2023).
#: Найдена 08.12.2026 бисекцией по дате первой правки через Wikidata API (`action=query&prop=revisions`),
#: **до расчёта частоты цели по этой границе**: Q116 690 596 создан 05.02.2023 22:36 UTC, Q116 691 130 — 06.02.2023
#: 00:26 UTC. Берём 116 691 000 (середина окна ≈ 500 номеров, на долю строк не влияет). Номера не строго
#: монотонны по времени (массовые заливки), поэтому граница приблизительна на сотни номеров.
DATA_START_QID_BOUNDARY = 116_691_000


def age_markdown(sample: pd.DataFrame, boundary: int = OLD_QID_BOUNDARY) -> str:
    """Частота цели на обучении по месяцам t0 для «старых» (номер QID < границы) и «новых» явлений."""
    tr = sample[sample["split"] == "train"]
    number = tr["qid"].str.slice(1).astype("int64")
    group = np.where(number < boundary, "старые", "новые")
    month = tr["t0"].dt.strftime("%Y-%m")
    t = (
        tr.assign(group=group, month=month)
        .groupby(["month", "group"])["y"]
        .agg(rows="size", y="mean")
        .unstack()
    )
    out = [f"Граница возраста: номер QID {fmt(boundary)} (меньше — «старые», не меньше — «новые»); зафиксирована до расчёта.",
           "", "| месяц t0 | строк: старые | y: старые | строк: новые | y: новые | доля новых строк |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for m, r in t.iterrows():
        share = r[("rows", "новые")] / (r[("rows", "новые")] + r[("rows", "старые")])
        out.append(f"| {m} | {fmt(r[('rows', 'старые')])} | {r[('y', 'старые')]:.2%} | {fmt(r[('rows', 'новые')])} | "
                   f"{r[('y', 'новые')]:.2%} | {share:.1%} |")  # fmt: skip
    first, last = sorted(set(month))[:3], sorted(set(month))[-3:]
    for title, months in (("первые три месяца", first), ("последние три месяца", last)):
        part = t.loc[months]
        rows_o, rows_n = part[("rows", "старые")].sum(), part[("rows", "новые")].sum()
        y_o = (part[("rows", "старые")] * part[("y", "старые")]).sum() / rows_o
        y_n = (part[("rows", "новые")] * part[("y", "новые")]).sum() / rows_n
        out.append(f"\n{title.capitalize()} ({months[0]} … {months[-1]}): старые {y_o:.2%}, новые {y_n:.2%}; новых строк {rows_n / (rows_o + rows_n):.1%}.")  # fmt: skip
    return "\n".join(out)


def origin_markdown(sample: pd.DataFrame) -> str:
    """Частота цели на обучении по кварталам: источник США и остальные (проверка смены состава)."""
    tr = sample[sample["split"] == "train"]
    quarter = tr["t0"].dt.to_period("Q").astype(str)
    us = tr["a"] == "US"
    g = tr.groupby([quarter, us])["y"].agg(rows="size", y="mean").unstack()
    out = [
        "| квартал t0 | доля строк с источником US | y: источник не US | y: источник US |",
        "|---|---|---|---|",
    ]
    for q, r in g.iterrows():
        n_us = r[("rows", True)]
        n_other = r[("rows", False)]
        share = "—" if pd.isna(n_us) else f"{n_us / (n_us + n_other):.0%}"
        y_us = "—" if pd.isna(r[("y", True)]) else f"{r[('y', True)]:.2%}"
        out.append(f"| {q} | {share} | {r[('y', False)]:.2%} | {y_us} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Сводка по выборке протокола 0001")
    ap.add_argument("--out", help="markdown-файл со сводкой")
    ap.add_argument(
        "--age", action="store_true", help="печать таблицы по возрасту QID (θ = 90, обучение)"
    )
    ap.add_argument("--theta", choices=KEYS, default="90")
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    if args.age:
        sample = load(data_dir, args.theta)
        sys.stdout.write(f"θ = {args.theta}\n")
        for boundary in (OLD_QID_BOUNDARY, DATA_START_QID_BOUNDARY):
            sys.stdout.write(f"\n{age_markdown(sample, boundary)}\n")
        sys.stdout.write(
            f"\nСмена состава: источник США и остальные\n\n{origin_markdown(sample)}\n"
        )
        return 0
    if not args.out:
        ap.error("нужен --out или --age")
    samples = {k: s for k in KEYS if (s := load(data_dir, k)) is not None}
    Path(args.out).write_text(summary_markdown(samples) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(f"записано {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
