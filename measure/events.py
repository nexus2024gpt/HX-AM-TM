"""События: первое устойчивое появление явления в стране (PIPELINE, шаг 3; протокол 0001, редакция 3).

    python -m measure.events                 # все пороги, 02.2023 – 07.2025
    python -m measure.events --report        # сводка: события по странам и месяцам, S0 / S1

Событие явления (QID) в стране C — день *d*, когда одновременно:
  1. суммарные просмотры ≥ θ (панель `identity.qid`, сумма по языковым разделам);
  2. в предыдущие 28 дней не было ни одного дня ≥ θ (окно тишины; день без строки — «меньше порога
     публикации», то есть тоже тишина);
  3. страна присутствовала в окне (`measure.presence.eligible_event_days`, окно 28, допуск 7 дыр):
     возвращение страны после отсутствия и пропуски источника не дают массы ложных «первых появлений».

Шум приватности σ ≈ 18,2 просмотра порождает ложные пересечения порога при любом θ, поэтому событие
**подтверждается**: хотя бы ещё один день из *d* + 1, *d* + 2 тоже ≥ θ (правило S1, основное).
Хранятся все кандидаты (S0 — правило редакции 2) с полем `confirmed_day` (день подтверждения или
пусто); S1 = строки с непустым `confirmed_day`. Признаки на момент t0 вправе брать только события с
`confirmed_day ≤ t0` (иначе утечка из будущего, TM-8).

Пороги θ: 90, 200, 500 и порог страны θ_c — 0,90-квантиль просмотров опубликованных строк страны на
обучающем периоде (06.02.2023–31.12.2024), в дни присутствия страны; считается один раз и пишется в
`derived/events/thresholds.json`. Страны — семь, без NL (протокол §14.1).

Общее событие (протокол §2): один QID в ≥ 2 странах в один день (< 24 ч) — `common_s0`/`common_s1`,
считается среди кандидатов S0 и среди подтверждённых S1 отдельно; из переходов исключается.

Результат — `derived/events/theta=<θ>/month=YYYY-MM.parquet`: `qid, country_code, day, views,
confirmed_day, n_same_day_s0, common_s0, n_same_day_s1, common_s1`. Окно месяца читается с запасом
28 дней назад и 2 дня вперёд, поэтому границы месяцев событий не теряют и не удваивают.

@invariant: панель и присутствие только читаются; число событий по стране и месяцу в отчёте не должно
иметь скачков (резкий скачок — дефект правила присутствия или данных, а не открытие)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import Settings
from identity import qid as qid_mod
from measure import presence as pr

WINDOW = 28
MAX_MISSING = 7
CONFIRM_DAYS = 2
PROTOCOL_COUNTRIES = ("BE", "DE", "GB", "US", "FR", "PL", "UA")
ABSOLUTE_THETAS = (90, 200, 500)
REL_QUANTILE = 0.90
TRAIN_FIRST = date(2023, 2, 6)
TRAIN_END = date(2024, 12, 31)
#: Просмотры выше этого в гистограмме квантиля сливаются в последнюю корзину (0,9-квантиль далеко ниже).
HIST_CAP = 200_000


def events_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "events"


def theta_dir(data_dir: Path, key: str) -> Path:
    return events_dir(data_dir) / f"theta={key}"


def find_events(
    rows: pd.DataFrame,
    theta: int | Mapping[str, int],
    eligible: pd.DataFrame,
    window: int = WINDOW,
    confirm_days: int = CONFIRM_DAYS,
) -> pd.DataFrame:
    """Кандидаты в события (правило S0) с подтверждением; `rows`: day, country_code, qid, views.

    `eligible` — таблица «день × страна → окно присутствия полное» (`eligible_event_days`). Строки
    должны покрывать `window` дней до интересующих дней и `confirm_days` после — иначе окно тишины
    и подтверждение посчитаны по неполным данным (это забота вызывающего, см. `build_month`).
    """
    thr = rows["country_code"].map(theta) if isinstance(theta, Mapping) else theta
    r = rows[rows["views"] >= thr].sort_values(["country_code", "qid", "day"], kind="stable")
    cc, q, day = r["country_code"], r["qid"], r["day"]
    same_prev = ((cc == cc.shift(1)) & (q == q.shift(1))).to_numpy()
    same_next = ((cc == cc.shift(-1)) & (q == q.shift(-1))).to_numpy()
    prev_day = day.shift(1).where(same_prev)
    next_day = day.shift(-1).where(same_next)
    gap_prev = (day - prev_day).dt.days
    quiet = (gap_prev.isna() | (gap_prev > window)).to_numpy()
    out = r[quiet].copy()
    nxt = next_day[quiet]
    out["confirmed_day"] = nxt.where((nxt - out["day"]).dt.days <= confirm_days)
    # присутствие страны в окне: берём значение на день события
    el = eligible.copy()
    el.index = pd.DatetimeIndex(el.index).astype("datetime64[ns]")
    long = el.stack().rename("eligible").reset_index()
    long.columns = ["day", "country_code", "eligible"]
    out["day"] = out["day"].astype("datetime64[ns]")
    out = out.merge(long, on=["day", "country_code"], how="left")
    out = out[out["eligible"].fillna(False).astype(bool)].drop(columns="eligible")
    return out.reset_index(drop=True)


def add_common_flags(ev: pd.DataFrame) -> pd.DataFrame:
    """Общее событие: один QID в ≥ 2 странах в один день — среди кандидатов (S0) и подтверждённых (S1)."""
    ev = ev.copy()
    ev["n_same_day_s0"] = (
        ev.groupby(["qid", "day"])["country_code"].transform("nunique").astype("int16")
    )
    ev["common_s0"] = ev["n_same_day_s0"] >= 2
    conf = ev["confirmed_day"].notna()
    n1 = ev[conf].groupby(["qid", "day"])["country_code"].transform("nunique")
    ev["n_same_day_s1"] = n1.reindex(ev.index).fillna(0).astype("int16")
    ev["common_s1"] = ev["n_same_day_s1"] >= 2
    return ev


def load_panel_range(
    data_dir: Path, start: date, end: date, countries: tuple[str, ...]
) -> pd.DataFrame:
    """Строки панели за [start, end]; qid — целое (без «Q»): быстрее сортировка и меньше памяти."""
    frames = []
    cur = date(start.year, start.month, 1)
    while cur <= end:
        path = qid_mod.panel_path(data_dir, f"{cur.year:04d}-{cur.month:02d}")
        if path.is_file():
            df = pd.read_parquet(
                path,
                columns=["day", "country_code", "qid", "views"],
                filters=[("country_code", "in", list(countries))],
            )
            frames.append(df[(df["day"] >= pd.Timestamp(start)) & (df["day"] <= pd.Timestamp(end))])
        cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    if not frames:
        return pd.DataFrame(columns=["day", "country_code", "qid", "views"])
    rows = pd.concat(frames, ignore_index=True)
    rows["qid"] = rows["qid"].str.slice(1).astype("int64")
    rows["views"] = rows["views"].astype("int64")
    return rows


def eligibility(data_dir: Path, countries: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(окно присутствия полное: день × страна; присутствие по дням) из derived/presence.parquet."""
    table = pd.read_parquet(data_dir / "derived" / "presence.parquet")
    table = table[table["country_code"].isin(countries)]
    wide = table.pivot(index="day", columns="country_code", values="present").astype(bool)
    return pr.eligible_event_days(wide, WINDOW, max_missing=MAX_MISSING), wide


def country_thresholds(
    data_dir: Path, countries: tuple[str, ...], present: pd.DataFrame, q: float = REL_QUANTILE
) -> dict[str, int]:
    """θ_c: q-квантиль просмотров опубликованных строк страны на обучающем периоде в дни присутствия."""
    hist = {c: np.zeros(HIST_CAP + 1, dtype=np.int64) for c in countries}
    for month in qid_mod.months_between("2023-02", "2024-12"):
        path = qid_mod.panel_path(data_dir, month)
        if not path.is_file():
            continue
        df = pd.read_parquet(path, columns=["day", "country_code", "views"])
        for c in countries:
            sub = df[df["country_code"] == c]
            days = pd.DatetimeIndex(sub["day"]).astype("datetime64[ns]")
            ok = present[c].reindex(days, fill_value=False).to_numpy(dtype=bool)
            views = sub["views"].to_numpy()[ok]
            hist[c] += np.bincount(np.minimum(views, HIST_CAP), minlength=HIST_CAP + 1)
    out = {}
    for c, h in hist.items():
        cum = np.cumsum(h)
        out[c] = int(np.searchsorted(cum, q * cum[-1]))
    return out


def build_month(
    data_dir: Path,
    month: str,
    thetas: dict[str, int | Mapping[str, int]],
    eligible: pd.DataFrame,
    countries: tuple[str, ...],
) -> dict[str, int]:
    """События месяца для каждого порога; пишет parquet, возвращает число кандидатов по порогам."""
    days = qid_mod.month_days(month)
    start, end = days[0] - timedelta(days=WINDOW), days[-1] + timedelta(days=CONFIRM_DAYS)
    rows = load_panel_range(data_dir, start, end, countries)
    counts = {}
    for key, theta in thetas.items():
        ev = find_events(rows, theta, eligible)
        ev = ev[(ev["day"] >= pd.Timestamp(days[0])) & (ev["day"] <= pd.Timestamp(days[-1]))]
        ev = add_common_flags(ev)
        ev["qid"] = "Q" + ev["qid"].astype(str)
        out = theta_dir(data_dir, key) / f"month={month}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(out) + ".tmp")
        ev.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(out)
        counts[key] = len(ev)
    return counts


def report(data_dir: Path, keys: list[str]) -> str:
    """События по странам и месяцам (S0 и S1) для порога 90 и сводка по порогам — глазами на скачки."""
    lines = []
    for key in keys:
        frames = [
            pd.read_parquet(f, columns=["country_code", "day", "confirmed_day"])
            for f in sorted(theta_dir(data_dir, key).glob("month=*.parquet"))
        ]
        if not frames:
            continue
        ev = pd.concat(frames, ignore_index=True)
        ev["month"] = ev["day"].dt.strftime("%Y-%m")
        s0 = ev.groupby(["month", "country_code"]).size().unstack(fill_value=0)
        s1 = (
            ev[ev["confirmed_day"].notna()]
            .groupby(["month", "country_code"])
            .size()
            .unstack(fill_value=0)
        )
        lines += [
            f"=== θ = {key}: всего S0 {len(ev)}, S1 {int(ev['confirmed_day'].notna().sum())} "
            f"({ev['confirmed_day'].notna().mean():.1%})"
        ]
        if key in ("90", "rel90"):
            lines += [
                "S0 по месяцам и странам:",
                s0.to_string(),
                "S1 по месяцам и странам:",
                s1.reindex(s0.index, fill_value=0).to_string(),
            ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="События по протоколу 0001 (редакция 3)")
    ap.add_argument("--from", dest="first", default="2023-02")
    ap.add_argument("--to", dest="last", default="2025-07")
    ap.add_argument(
        "--report", action="store_true", help="только сводка по уже посчитанным событиям"
    )
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    keys = [str(t) for t in ABSOLUTE_THETAS] + ["rel90"]
    if args.report:
        sys.stdout.write(report(data_dir, keys) + "\n")
        return 0
    eligible, present = eligibility(data_dir, PROTOCOL_COUNTRIES)
    theta_c = country_thresholds(data_dir, PROTOCOL_COUNTRIES, present)
    events_dir(data_dir).mkdir(parents=True, exist_ok=True)
    (events_dir(data_dir) / "thresholds.json").write_text(
        json.dumps(
            {
                "quantile": REL_QUANTILE,
                "train": [str(TRAIN_FIRST), str(TRAIN_END)],
                "theta_c": theta_c,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    sys.stdout.write(f"θ_c (0,90-квантиль на обучении): {theta_c}\n")
    thetas: dict[str, int | Mapping[str, int]] = {str(t): t for t in ABSOLUTE_THETAS}
    thetas["rel90"] = theta_c
    for month in qid_mod.months_between(args.first, args.last):
        counts = build_month(data_dir, month, thetas, eligible, PROTOCOL_COUNTRIES)
        sys.stdout.write(f"{month}: " + ", ".join(f"θ={k}: {v}" for k, v in counts.items()) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
