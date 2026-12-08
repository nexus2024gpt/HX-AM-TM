"""События протокола 0002: правила 0001 ред. 3 по данным до границы этапа (протокол 0002, §3–4, §15.1).

    python -m p0002.events        # пороги θ_c (один раз) и события всех месяцев до границы этапа

Правило события — как в 0001 (`measure.events.find_events`): S1, окно тишины 28 дней, присутствие страны
с допуском 7 дыр, четыре порога, сумма по разделам. Отличия 0002:

- θ_c — 0,90-квантиль просмотров страны на **обучении 0002** (06.02.2023–30.06.2025, дни присутствия);
  считается один раз и пишется в `derived/p0002/events/thresholds.json`; существующий файл не пересчитывается
  (после открытия периода порог тот же, что до него);
- данные читаются только до границы этапа (`p0002.bounds`): подтверждение 1–2 дня спустя для последних
  дней этапа не наступает, событие остаётся кандидатом S0 (§15.1);
- результат — `derived/p0002/events/theta=<θ>/month=YYYY-MM.parquet`, те же колонки, что в 0001.

@invariant: данные позже границы этапа не читаются; θ_c считается только по обучению и только один раз
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import Settings
from identity import qid as qid_mod
from measure import events as ev
from measure import presence as pr
from p0002 import bounds as bd


def events_dir(data_dir: Path) -> Path:
    return bd.derived_dir(data_dir) / "events"


def theta_dir(data_dir: Path, key: str) -> Path:
    return events_dir(data_dir) / f"theta={key}"


def eligibility(present: pd.DataFrame) -> pd.DataFrame:
    """Окно присутствия события (28 дней, допуск 7) — как в 0001."""
    return pr.eligible_event_days(present, ev.WINDOW, max_missing=ev.MAX_MISSING)


def country_thresholds(data_dir: Path, present: pd.DataFrame) -> dict[str, int]:
    """θ_c: 0,90-квантиль просмотров опубликованных строк страны на обучении 0002 в дни присутствия."""
    hist = {c: np.zeros(ev.HIST_CAP + 1, dtype=np.int64) for c in bd.COUNTRIES}
    for month in bd.months("2023-02", bd.TRAIN_CUTOFF):
        path = bd.panel_path(data_dir, month)
        if not path.is_file():
            continue
        df = pd.read_parquet(
            path,
            columns=["day", "country_code", "views"],
            filters=[("day", "<=", pd.Timestamp(bd.TRAIN_CUTOFF))],
        )
        for c in bd.COUNTRIES:
            sub = df[df["country_code"] == c]
            days = pd.DatetimeIndex(sub["day"]).astype("datetime64[ns]")
            ok = present[c].reindex(days, fill_value=False).to_numpy(dtype=bool)
            views = sub["views"].to_numpy()[ok]
            hist[c] += np.bincount(np.minimum(views, ev.HIST_CAP), minlength=ev.HIST_CAP + 1)
    out = {}
    for c, h in hist.items():
        cum = np.cumsum(h)
        out[c] = int(np.searchsorted(cum, ev.REL_QUANTILE * cum[-1]))
    return out


def thresholds(data_dir: Path) -> dict[str, int]:
    """θ_c из файла; если файла нет — посчитать по обучению и записать (один раз)."""
    path = events_dir(data_dir) / "thresholds.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))["theta_c"]
    present = bd.read_presence(data_dir, bd.TRAIN_CUTOFF)
    theta_c = country_thresholds(data_dir, present)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"quantile": ev.REL_QUANTILE, "train": [str(bd.DATA_FIRST), str(bd.TRAIN_CUTOFF)],
              "theta_c": theta_c}  # fmt: skip
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return theta_c


def all_thetas(theta_c: Mapping[str, int]) -> dict[str, int | Mapping[str, int]]:
    out: dict[str, int | Mapping[str, int]] = {str(t): t for t in ev.ABSOLUTE_THETAS}
    out["rel90"] = dict(theta_c)
    return out


def build_month(
    data_dir: Path,
    month: str,
    thetas: Mapping[str, int | Mapping[str, int]],
    eligible: pd.DataFrame,
    limit,
) -> dict[str, int]:
    """События месяца по всем порогам; данные читаются только до `limit`."""
    days = qid_mod.month_days(month)
    bd.check_day(days[0], limit)
    start, end = days[0] - timedelta(days=ev.WINDOW), days[-1] + timedelta(days=ev.CONFIRM_DAYS)
    rows = bd.load_panel(data_dir, start, end, limit)
    last = min(days[-1], limit)
    counts = {}
    for key, theta in thetas.items():
        found = ev.find_events(rows, theta, eligible)
        found = found[
            (found["day"] >= pd.Timestamp(days[0])) & (found["day"] <= pd.Timestamp(last))
        ]
        found = ev.add_common_flags(found)
        found["qid"] = "Q" + found["qid"].astype(str)
        out = theta_dir(data_dir, key) / f"month={month}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(out) + ".tmp")
        found.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(out)
        counts[key] = len(found)
    return counts


def load_events(data_dir: Path, key: str, limit) -> pd.DataFrame:
    """Все кандидаты порога `key` (S0) с `confirmed_day`; события и подтверждения позже границы отброшены."""
    files = sorted(theta_dir(data_dir, key).glob("month=*.parquet"))
    frames = [pd.read_parquet(f) for f in files if f.stem.split("=")[1] <= f"{limit:%Y-%m}"]
    if not frames:
        return pd.DataFrame(columns=["qid", "country_code", "day", "views", "confirmed_day"])
    out = pd.concat(frames, ignore_index=True)
    out = out[out["day"] <= pd.Timestamp(limit)].copy()
    out.loc[out["confirmed_day"] > pd.Timestamp(limit), "confirmed_day"] = pd.NaT
    return out.reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="События протокола 0002 до границы этапа")
    ap.add_argument("--from", dest="first", default="2023-02")
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    limit = bd.cutoff(data_dir)
    theta_c = thresholds(data_dir)
    sys.stdout.write(f"граница этапа {limit}; θ_c (обучение 0002): {theta_c}\n")
    eligible = eligibility(bd.read_presence(data_dir, limit))
    thetas = all_thetas(theta_c)
    for month in bd.months(args.first, limit):
        counts = build_month(data_dir, month, thetas, eligible, limit)
        sys.stdout.write(f"{month}: " + ", ".join(f"θ={k}: {v}" for k, v in counts.items()) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
