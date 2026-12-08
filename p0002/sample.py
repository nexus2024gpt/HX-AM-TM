"""Выборка протокола 0002: строки (QID, B) на t0 **эпизода нового явления** (протокол 0002, §3, §5, §6, §15).

    python -m p0002.sample        # выборка обучения по всем порогам (до открытия — только обучение)

**Эпизод.** Явление (QID) «новое» в день d, если в каждой из семи стран ни в один из дней [d − 180, d − 1] у него
не было значения ≥ θ, а окно годно: в каждой стране не больше 7 дней отсутствия (TM-5: день отсутствия — не
«тишина»). Начало эпизода — подтверждённое событие (S1) в день d; t0 — его подтверждение; страны-источники —
события того же дня d, подтверждённые к t0. Первое после тишины значение ≥ θ должно быть самим событием:
одиночное неподтверждённое пересечение порога тишину нарушает (строго по определению §3). Одно явление даёт
несколько эпизодов, не чаще раза в 180 дней.

«Значение ≥ θ» ищется по всей панели (а не только по событиям): для каждого дня события берётся последний
предыдущий день, когда у QID было значение ≥ θ хоть в одной из семи стран. Панель читается помесячно, по
порядку, с переносом «последнего активного дня» через границу месяца.

**Строка** — (QID, B) на t0, как в 0001 (§14.7 ред. 3), но «уже было в B» — только внутри эпизода (§15.3):
событие в B с днём ≥ d и подтверждением ≤ t0 строку снимает. Цель y — подтверждённое событие в B в
[t0 + 1, t0 + 14]. Окно присутствия B на 14 дней вперёд полное.

**Признаки** — как в 0001 (`explain.features`) плюс размеры стран: `log_size_a`, `log_size_b` =
log(1 + среднее число опубликованных строк страны в день за присутствовавшие дни [t0 − 28, t0 − 1]) (§6).
Частота коридора — по испытаниям обучения 0002, закрытым к `min(t0, 30.06.2025) − 16`.

**Выборки:** обучение — t0 ≤ 14.06.2025; отложенный период — t0 01.07–15.12.2025, строится **только после
открытия** (`p0002.lock`); до открытия функция его строк не порождает.

@invariant: данные позже границы этапа не читаются; ни один признак не использует данные позже t0
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import Settings
from explain import features as ft
from measure import corridors as co
from measure import presence as pr
from measure import transitions as tr
from p0002 import bounds as bd
from p0002 import events as pe

EPOCH = pd.Timestamp("2023-01-01")
HORIZON = ft.HORIZON
SIZE_WINDOW = 28
FEATURES_0001 = [
    "log_views_d",
    "log_views_T",
    "growth",
    "n_projects_d",
    "corr_p",
    "corr_n",
    "corr_tau_mean",
]
SPLITS_TRAIN = {"train": (bd.DATA_FIRST, bd.TRAIN_T0_LAST)}
SPLITS_HOLDOUT = {"test": (bd.HOLDOUT_T0_FIRST, bd.HOLDOUT_T0_LAST)}

#: Просмотры и число разделов страны-источника по ключам (qid, country_code, day).
PanelLookup = Callable[[pd.DataFrame], pd.DataFrame]


# ---------- тишина 180 дней ----------


def silence_window_ok(present: pd.DataFrame) -> pd.Series:
    """День d годен для «нового явления»: окно [d − 180, d − 1] наблюдалось во всех семи странах (допуск 7)."""
    ok = pr.eligible_event_days(present, bd.SILENCE_DAYS, max_missing=bd.SILENCE_MAX_MISSING)
    return ok.all(axis=1)


def active_days(rows: pd.DataFrame, theta: int | Mapping[str, int]) -> pd.DataFrame:
    """Уникальные (qid, di) — дни, когда у QID было значение ≥ θ хоть в одной стране; di — дни от EPOCH."""
    thr = rows["country_code"].map(theta) if isinstance(theta, Mapping) else theta
    act = rows.loc[rows["views"] >= thr, ["qid", "day"]]
    out = pd.DataFrame(
        {"qid": act["qid"].to_numpy(), "di": (act["day"] - EPOCH).dt.days.to_numpy()}
    )
    return out.drop_duplicates().sort_values(["qid", "di"], ignore_index=True)


def previous_active(act: pd.DataFrame, carry: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Для каждого активного дня — предыдущий активный день того же QID (`prev`, NaN — не было).

    `carry` — последний активный день QID до этого куска данных; возвращается обновлённый `carry`.
    """
    act = act.sort_values(["qid", "di"], ignore_index=True)
    prev = act.groupby("qid")["di"].shift(1)
    first = prev.isna()
    prev[first] = act.loc[first, "qid"].map(carry)
    act = act.assign(prev=prev)
    last = act.groupby("qid")["di"].max()
    return act, last.combine_first(carry)


def episode_info(events: pd.DataFrame, prev: pd.DataFrame, silence_ok: pd.Series) -> pd.DataFrame:
    """Начала эпизодов: (qid, d, t0, a, views_d, n_origin, from_*) по подтверждённым событиям.

    `events` — подтверждённые события (qid — целое, day, country_code, views, confirmed_day);
    `prev` — (qid, di, prev) из `previous_active`; `silence_ok` — `silence_window_ok`.
    """
    e = events.assign(di=(events["day"] - EPOCH).dt.days)
    e = e.merge(prev[["qid", "di", "prev"]], on=["qid", "di"], how="left")
    quiet = e["prev"].isna() | (e["di"] - e["prev"] > bd.SILENCE_DAYS)
    ok = e["day"].map(silence_ok).fillna(False).astype(bool)
    o = e[quiet & ok].copy()
    o["t0"] = o.groupby(["qid", "day"])["confirmed_day"].transform("min")
    o = o[o["confirmed_day"] <= o["t0"]]
    top = o.sort_values(["qid", "day", "views"], ascending=[True, True, False]).drop_duplicates(
        ["qid", "day"]
    )
    info = top.rename(columns={"country_code": "a", "day": "d", "views": "views_d"})[
        ["qid", "a", "d", "t0", "views_d"]
    ]
    info = info.merge(o.groupby(["qid", "day"]).size().rename("n_origin").reset_index().rename(columns={"day": "d"}),
                      on=["qid", "d"])  # fmt: skip
    flags = o.assign(v=1).pivot_table(
        index=["qid", "day"], columns="country_code", values="v", fill_value=0
    )
    flags = (
        flags.reindex(columns=list(bd.COUNTRIES), fill_value=0).add_prefix("from_").reset_index()
    )
    return info.merge(flags.rename(columns={"day": "d"}), on=["qid", "d"]).reset_index(drop=True)


# ---------- размеры стран ----------


def country_sizes(coverage: pd.DataFrame, present: pd.DataFrame) -> pd.DataFrame:
    """День × страна: log(1 + среднее число строк в день за присутствовавшие дни [t − 28, t − 1])."""
    wide = coverage.pivot(index="day", columns="country_code", values="rows").reindex(present.index)
    wide = wide.reindex(columns=present.columns).where(present)
    mean = wide.rolling(SIZE_WINDOW, min_periods=1).mean().shift(1)
    return np.log1p(mean)


# ---------- строки ----------


def sample_rows(
    info: pd.DataFrame,
    events: pd.DataFrame,
    eligible: pd.DataFrame,
    lookup: PanelLookup,
    trials: dict[tuple[str, str], pd.DataFrame],
    sizes: pd.DataFrame,
    splits: Mapping[str, tuple[date, date]],
    train_end: date = bd.TRAIN_CUTOFF,
) -> pd.DataFrame:
    """Таблица (QID, B) на t0 эпизода: признаки, `y`, `tau`, `split`."""
    info = info.copy()
    info["split"] = ""
    for name, (first, last) in splits.items():
        inside = (info["t0"] >= pd.Timestamp(first)) & (info["t0"] <= pd.Timestamp(last))
        info.loc[inside, "split"] = name
    info = info[info["split"] != ""]

    rows = info.merge(pd.DataFrame({"b": list(bd.COUNTRIES)}), how="cross")
    for c in bd.COUNTRIES:  # страны-источники строк не порождают
        rows = rows[~((rows["b"] == c) & (rows[f"from_{c}"] == 1))]
    rows = rows.reset_index(drop=True)

    ok = pd.concat(
        [
            co.window_ok(eligible[c]).rename("ok").rename_axis("t0").reset_index().assign(b=c)
            for c in bd.COUNTRIES
        ],
        ignore_index=True,
    )
    ok["t0"] = ok["t0"].astype("datetime64[ns]")
    rows["t0"] = rows["t0"].astype("datetime64[ns]")
    rows = rows.merge(ok, on=["t0", "b"], how="left")
    rows = rows[rows["ok"].fillna(False).astype(bool)].drop(columns="ok")

    # события B того же QID внутри эпизода (день ≥ d): подтверждённое к t0 — строки нет; в окне цели — y = 1
    b_events = events[["qid", "country_code", "day", "confirmed_day"]].rename(
        columns={"country_code": "b", "day": "e_day", "confirmed_day": "e_conf"}
    )
    mm = rows[["qid", "b", "t0", "d"]].merge(b_events, on=["qid", "b"])
    mm = mm[mm["e_day"] >= mm["d"]]
    known = mm[mm["e_conf"] <= mm["t0"]][["qid", "d", "b"]].drop_duplicates().assign(known=True)
    rows = rows.merge(known, on=["qid", "d", "b"], how="left")
    rows = rows[rows["known"].isna()].drop(columns="known")
    in_window = (mm["e_day"] >= mm["t0"] + pd.Timedelta(days=1)) & (
        mm["e_day"] <= mm["t0"] + pd.Timedelta(days=HORIZON)
    )
    hit = mm[in_window].sort_values("e_day").drop_duplicates(["qid", "d", "b"])
    hit = hit.assign(tau=(hit["e_day"] - hit["d"]).dt.days)[["qid", "d", "b", "tau"]]
    rows = rows.merge(hit, on=["qid", "d", "b"], how="left")
    rows["y"] = rows["tau"].notna().astype("int8")
    rows = rows.reset_index(drop=True)

    keys = pd.concat(
        [rows[["qid", "a", "d"]].rename(columns={"a": "country_code", "d": "day"}),
         rows[["qid", "a", "t0"]].rename(columns={"a": "country_code", "t0": "day"})],
        ignore_index=True,
    ).drop_duplicates()  # fmt: skip
    seen = lookup(keys).rename(columns={"views": "v", "n_projects": "np_"})
    at_d = seen.rename(columns={"day": "d", "country_code": "a", "np_": "n_projects_d"})
    at_t = seen.rename(columns={"day": "t0", "country_code": "a", "v": "views_T"})
    rows = rows.merge(at_d[["qid", "a", "d", "n_projects_d"]], on=["qid", "a", "d"], how="left")
    rows = rows.merge(at_t[["qid", "a", "t0", "views_T"]], on=["qid", "a", "t0"], how="left")
    rows["views_T"] = rows["views_T"].fillna(0).astype("float64")
    rows["n_projects_d"] = rows["n_projects_d"].fillna(1).astype("float64")
    rows["log_views_d"] = np.log1p(rows["views_d"].astype("float64"))
    rows["log_views_T"] = np.log1p(rows["views_T"])
    rows["growth"] = (rows["views_T"] + 1.0) / (rows["views_d"].astype("float64") + 1.0)

    rows = pd.concat([rows, ft.corridor_features(rows, trials, train_end)], axis=1)
    size_long = (
        sizes.rename_axis("t0").reset_index().melt(id_vars="t0", var_name="c", value_name="s")
    )
    size_long["t0"] = size_long["t0"].astype("datetime64[ns]")
    for side, col in (("a", "log_size_a"), ("b", "log_size_b")):
        part = size_long.rename(columns={"c": side, "s": col})
        rows = rows.merge(part, on=["t0", side], how="left")
    for c in bd.COUNTRIES:
        rows[f"to_{c}"] = (rows["b"] == c).astype("int8")
    rows["qid"] = "Q" + rows["qid"].astype(str)
    cols = (["qid", "b", "split", "t0", "d", "y", "tau", "a", "n_origin"]
            + [f"from_{c}" for c in bd.COUNTRIES] + [f"to_{c}" for c in bd.COUNTRIES]
            + FEATURES_0001 + ["log_size_a", "log_size_b"])  # fmt: skip
    return rows[cols].sort_values(["t0", "qid", "b"], ignore_index=True)


# ---------- данные ----------


def panel_lookup(data_dir: Path, limit: date) -> PanelLookup:
    """Просмотры и число разделов по ключам (qid — целое, страна, день); только дни до границы."""

    def lookup(keys: pd.DataFrame) -> pd.DataFrame:
        frames = []
        keys = keys[keys["day"] <= pd.Timestamp(limit)]
        for month, part in keys.groupby(keys["day"].dt.strftime("%Y-%m")):
            path = bd.panel_path(data_dir, str(month))
            if not path.is_file():
                continue
            panel = pd.read_parquet(path, columns=["day", "country_code", "qid", "views", "n_projects"],
                                    filters=[("day", "<=", pd.Timestamp(limit))])  # fmt: skip
            panel["day"] = panel["day"].astype("datetime64[ns]")
            panel["qid"] = panel["qid"].str.slice(1).astype("int64")
            part = part.assign(day=part["day"].astype("datetime64[ns]"))
            frames.append(part.merge(panel, on=["qid", "country_code", "day"], how="inner"))
        cols = ["qid", "country_code", "day", "views", "n_projects"]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)

    return lookup


def scan_previous_active(
    data_dir: Path, theta: int | Mapping[str, int], event_keys: pd.DataFrame, limit: date
) -> pd.DataFrame:
    """Предыдущий активный день для каждого (qid, di) из `event_keys`: панель помесячно, по порядку."""
    carry = pd.Series(dtype="float64")
    wanted = event_keys.assign(
        month=(EPOCH + pd.to_timedelta(event_keys["di"], unit="D")).dt.strftime("%Y-%m")
    )
    out = []
    for month in bd.months("2023-02", limit):
        first = date.fromisoformat(month + "-01")
        last = (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        rows = bd.load_panel(data_dir, first, last, limit)
        act, carry = previous_active(active_days(rows, theta), carry)
        need = wanted[wanted["month"] == month][["qid", "di"]]
        out.append(need.merge(act, on=["qid", "di"], how="left"))
    return pd.concat(out, ignore_index=True)


def build(
    data_dir: Path, key: str, theta, limit: date, splits: Mapping[str, tuple[date, date]]
) -> pd.DataFrame:
    """Выборка порога `key` по данным до `limit` для выборок `splits`."""
    present = bd.read_presence(data_dir, limit)
    eligible = pe.eligibility(present)
    events = pe.load_events(data_dir, key, limit)
    conf = events[events["confirmed_day"].notna()].copy()
    conf["qid"] = conf["qid"].str.slice(1).astype("int64")
    conf["day"] = conf["day"].astype("datetime64[ns]")
    conf["confirmed_day"] = conf["confirmed_day"].astype("datetime64[ns]")
    keys = pd.DataFrame({"qid": conf["qid"], "di": (conf["day"] - EPOCH).dt.days}).drop_duplicates()
    prev = scan_previous_active(data_dir, theta, keys, limit)
    info = episode_info(conf, prev, silence_window_ok(present))

    clean = tr.select_events(events, "S1")
    clean["qid"] = clean["qid"].str.slice(1).astype("int64")
    clean["day"] = clean["day"].astype("datetime64[ns]")
    ok = {c: co.window_ok(eligible[c]) for c in bd.COUNTRIES}
    by_country = {c: g for c, g in clean.groupby("country_code")}
    trials = {
        (a, b): co.pair_trials(by_country[a], by_country[b], ok[b], bd.DATA_FIRST, bd.TRAIN_CUTOFF)
        for a in bd.COUNTRIES for b in bd.COUNTRIES if a != b and a in by_country and b in by_country
    }  # fmt: skip
    sizes = country_sizes(bd.read_coverage(data_dir, limit), present)
    return sample_rows(info, conf, eligible, panel_lookup(data_dir, limit), trials, sizes, splits)


def samples_dir(data_dir: Path) -> Path:
    return bd.derived_dir(data_dir) / "samples"


def main() -> int:
    data_dir = Settings.load().data_dir
    limit = bd.TRAIN_CUTOFF  # выборка обучения строится по данным обучения и после открытия
    thetas = pe.all_thetas(pe.thresholds(data_dir))
    samples_dir(data_dir).mkdir(parents=True, exist_ok=True)
    for key in bd.KEYS:
        sample = build(data_dir, key, thetas[key], limit, SPLITS_TRAIN)
        out = samples_dir(data_dir) / f"theta={key}_train.parquet"
        tmp = Path(str(out) + ".tmp")
        sample.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(out)
        line = f"θ={key}: строк обучения {len(sample):,}, эпизодов {sample[['qid', 'd']].drop_duplicates().shape[0]:,}, y = {sample['y'].mean():.2%}, t0 {sample['t0'].min():%d.%m.%Y}–{sample['t0'].max():%d.%m.%Y}"
        sys.stdout.write(line.replace(",", " ") + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
