"""Сводка по коридорам для отчёта: сила связей, устойчивость по порогам, направленность и связь с размером страны.

    python -m measure.corridors_report --out experiments/0001-koridory-obuchenie.md

Числа считает код (TM-2). Читает только `derived/corridors/theta=<θ>.parquet`. Таблица коридоров
говорит «после события в A событие того же QID в B бывает чаще, чем в случайный день» (`lift`), но не
говорит, кто ведёт: для этого — доля переходов «A первым» (`dir_share`). **Лидерство страны** —
средняя `dir_share` по всем её направлениям; **размер** — среднее число испытаний `n_a` (событий страны
в окнах, где B наблюдалась). Если порядок стран по лидерству совпадает с порядком по размеру, направление
в данных во многом отражает размер аудитории (событие раньше дотягивает до порога там, где зрителей
больше), а не «миграцию»: ревью §4.1 предупреждало об этом.

@invariant: только чтение таблиц коридоров; пишется один markdown-файл
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from collect.config import Settings
from measure import corridors as co
from measure import events as ev

KEYS = [str(t) for t in ev.ABSOLUTE_THETAS] + ["rel90"]


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for key in KEYS:
        path = co.corridors_dir(data_dir) / f"theta={key}.parquet"
        if path.is_file():
            out[key] = pd.read_parquet(path)
    return out


def leadership(table: pd.DataFrame) -> pd.DataFrame:
    """По странам: лидерство (средняя доля «A первым»), размер (среднее число испытаний)."""
    lead = table.groupby("a")["dir_share"].mean().rename("lead")
    size = table.groupby("a")["n_a"].mean().rename("size")
    return pd.concat([lead, size], axis=1).sort_values("lead", ascending=False)


def rank_corr(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Корреляция рангов `lift` между порогами по одним и тем же парам."""
    lifts = pd.concat({k: v.set_index(["a", "b"])["lift"] for k, v in tables.items()}, axis=1)
    return lifts.corr(method="spearman")


def md_matrix(df: pd.DataFrame) -> str:
    """Квадратная таблица чисел в markdown (без внешних пакетов: `to_markdown` требует tabulate)."""
    head = "| θ | " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|---" * (len(df.columns) + 1) + "|"
    rows = [f"| {i} | " + " | ".join(f"{v:.2f}" for v in r) + " |" for i, r in df.iterrows()]
    return "\n".join([head, sep, *rows])


def fmt_int(x: float) -> str:
    return f"{int(x):,}".replace(",", " ")


def summary_markdown(tables: dict[str, pd.DataFrame]) -> str:
    if not tables:
        return "## Итоги по порогам\n\nКоридоры не посчитаны."
    out = ["## Итоги по порогам", "",
           "| θ | пар | статус corridor | lift: минимум | медиана | максимум | пар с lift > 1 |",
           "|---|---|---|---|---|---|---|"]  # fmt: skip
    robust = None
    for key, t in tables.items():
        found = {(r.a, r.b) for r in t.itertuples() if r.status == "corridor"}
        robust = found if robust is None else robust & found
        out.append(
            f"| {key} | {len(t)} | {len(found)} | {t.lift.min():.2f} | {t.lift.median():.2f} | "
            f"{t.lift.max():.2f} | {int((t.lift > 1).sum())} |"
        )
    every = {(r.a, r.b) for r in next(iter(tables.values())).itertuples()}
    unstable = sorted(every - robust)
    names = ", ".join(f"{a} → {b}" for a, b in unstable) or "нет"
    out += ["", f"Статус «corridor» при **всех** порогах сразу: {len(robust)} из {len(every)}.",
            f"Не выдерживают всех порогов: {names}.",
            "", "Корреляция рангов `lift` между порогами (Спирмен):", "",
            md_matrix(rank_corr(tables))]  # fmt: skip

    ref = tables.get("90", next(iter(tables.values())))
    cols = ["a", "b", "n_a", "k_ab", "p_ab", "p0", "lift", "tau_median", "dir_share", "p_dir"]
    out += ["", "## Сильнейшие и слабейшие направления (θ = 90, по `lift`)", "",
            "| A → B | испытаний | попаданий | p_ab | p0 | lift | лаг τ (медиана, дн.) | доля «A первым» |",
            "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    top = pd.concat([ref[cols].head(8), ref[cols].tail(4)])
    for r in top.itertuples():
        out.append(f"| {r.a} → {r.b} | {fmt_int(r.n_a)} | {fmt_int(r.k_ab)} | {r.p_ab:.4f} | {r.p0:.4f} | "
                   f"{r.lift:.2f} | {r.tau_median:.0f} | {r.dir_share:.2f} |")  # fmt: skip

    out += [
        "",
        "## Лидерство страны и размер аудитории",
        "",
        "| θ | порядок стран по лидерству (доля «A первым») | Спирмен: лидерство ↔ размер |",
        "|---|---|---|",
    ]
    for key, t in tables.items():
        ld = leadership(t)
        rho = spearmanr(ld["lead"], ld["size"]).statistic
        order = " > ".join(f"{c} {v:.2f}" for c, v in ld["lead"].items())
        out.append(f"| {key} | {order} | {rho:.2f} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Сводка по коридорам протокола 0001")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    text = summary_markdown(load_tables(Settings.load().data_dir))
    Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(f"записано {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
