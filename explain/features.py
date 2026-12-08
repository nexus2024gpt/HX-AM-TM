"""Выборка и признаки: строка (QID, B) на момент t0 — прогноз «появится ли явление в стране B за 14 дней» (PIPELINE, шаг 5; протокол ред. 3 §14.7–14.8).

    python -m explain.features        # derived/samples/theta=<θ>.parquet по всем порогам

**Строка выборки** — пара (QID, B). Для каждого QID берётся его **первое** подтверждённое событие среди
семи стран (минимальный день *d*; если в тот день событий в нескольких странах — все они «страны-
источники»). Прогноз выдаётся в день **t0 = подтверждения** этого события (S1 подтверждается через 1–2
дня, раньше системе событие неизвестно). Для каждой страны B, где у QID к t0 нет подтверждённого события,
получается строка; цель `y = 1`, если у QID есть подтверждённое событие в B в день из [t0 + 1, t0 + 14]
(`tau` — лаг от дня первого события *d*). Событие в B, которое уже произошло, но к t0 ещё не подтверждено,
строки не лишает и даёт `y = 0`: ровно так выглядел бы исход у живой системы (в B не бывает двух
событий подряд раньше чем через 29 дня).

**Утечки.** Признаки строки используют только то, что известно в t0: события с `confirmed_day ≤ t0`,
просмотры по день t0 включительно, частоту коридора — только по закрытым и подтверждённым испытаниям
до `min(t0, train_end) − 16` (для строк проверки частота «заморожена» на конце обучения, как велит
протокол; для обучающих — скользящая). Строки обучения: t0 ≤ train_end − 14; проверки: 01.01–16.06.2025
(исход до 30.06.2025); остальное — разрыв (исход выходит за период) и в выборку не входит. Окно
присутствия B на 14 дней вперёд должно быть полным, иначе событие там невозможно и «нет» ничего не значит.

**Признаки.** Страны-источники (`from_<страна>`) и число их (`n_origin` — основа второго базового уровня
«число стран за первые сутки»); страна цели (`to_<страна>`); просмотры первой страны в день события и
в t0 (логарифм) и их отношение; число языковых разделов; **частота коридора** A → B по закрытым
испытаниям (`corr_p`, число испытаний `corr_n`, средний лаг `corr_tau_mean`; `corr_p` — основа третьего
базового уровня «прошлый коридор»). Всё остальное (H, ветвление, праздники) — протокол 0002.

@invariant: события, панель и присутствие только читаются; ни один признак не использует данные позже t0
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import Settings
from identity import qid as qid_mod
from measure import corridors as co
from measure import events as ev
from measure import transitions as tr

COUNTRIES = ev.PROTOCOL_COUNTRIES
HORIZON = tr.MAX_LAG
TRAIN_END = co.TRAIN_END
TEST_FIRST = date(2025, 1, 1)
TEST_END = date(2025, 6, 30)
#: Испытание коридора закрыто и подтверждено через 14 + 2 дня после A-события.
CLOSE_LAG = tr.MAX_LAG + ev.CONFIRM_DAYS

#: Просмотры первой страны по ключам (qid, country_code, day) → колонки views, n_projects.
PanelLookup = Callable[[pd.DataFrame], pd.DataFrame]


def load_events(data_dir: Path, key: str) -> pd.DataFrame:
    """Подтверждённые события порога `key` (все, включая общие) с просмотрами в день события."""
    files = sorted(ev.theta_dir(data_dir, key).glob("month=*.parquet"))
    cols = ["qid", "country_code", "day", "views", "confirmed_day"]
    frames = [pd.read_parquet(f, columns=cols) for f in files]
    events = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    return events[events["confirmed_day"].notna()].reset_index(drop=True)


def first_events(sel: pd.DataFrame) -> pd.DataFrame:
    """По QID: день первого события *d*, момент прогноза t0, страны-источники, первая страна."""
    first_day = sel.groupby("qid")["day"].transform("min")
    o = sel[sel["day"] == first_day].copy()
    o["t0"] = o.groupby("qid")["confirmed_day"].transform("min")
    o = o[o["confirmed_day"] <= o["t0"]]  # источники, известные в t0
    top = o.sort_values(["qid", "views"], ascending=[True, False]).drop_duplicates("qid")
    info = top.rename(columns={"country_code": "a", "day": "d", "views": "views_d"})[
        ["qid", "a", "d", "t0", "views_d"]
    ]
    info = info.merge(o.groupby("qid").size().rename("n_origin").reset_index(), on="qid")
    flags = o.assign(v=1).pivot_table(index="qid", columns="country_code", values="v", fill_value=0)
    flags = flags.reindex(columns=list(COUNTRIES), fill_value=0).add_prefix("from_").reset_index()
    return info.merge(flags, on="qid")


def corridor_features(
    rows: pd.DataFrame, trials: dict[tuple[str, str], pd.DataFrame], train_end: date
) -> pd.DataFrame:
    """Частота коридора A → B по испытаниям, закрытым к t0 (для проверки — к концу обучения)."""
    out = pd.DataFrame({"corr_p": 0.0, "corr_n": 0, "corr_tau_mean": 0.0}, index=rows.index).astype(
        {"corr_n": "int64"}
    )
    cap = pd.Timestamp(train_end)
    for (a, b), idx in rows.groupby(["a", "b"]).groups.items():
        tri = trials.get((a, b))
        if tri is None or tri.empty:
            continue
        days = tri["day"].to_numpy("datetime64[ns]")
        cum_hit = np.cumsum(tri["hit"].to_numpy(dtype=np.int64))
        cum_tau = np.cumsum(tri["tau"].fillna(0.0).to_numpy())
        t0 = rows.loc[idx, "t0"].clip(upper=cap)
        cutoff = (t0 - pd.Timedelta(days=CLOSE_LAG)).to_numpy("datetime64[ns]")
        n = np.searchsorted(days, cutoff, side="right")
        k = np.where(n > 0, cum_hit[np.maximum(n - 1, 0)], 0)
        tau_sum = np.where(n > 0, cum_tau[np.maximum(n - 1, 0)], 0.0)
        out.loc[idx, "corr_n"] = n
        out.loc[idx, "corr_p"] = np.where(n > 0, k / np.maximum(n, 1), 0.0)
        out.loc[idx, "corr_tau_mean"] = np.where(k > 0, tau_sum / np.maximum(k, 1), 0.0)
    return out


def build_samples(
    sel: pd.DataFrame,
    eligible: pd.DataFrame,
    lookup: PanelLookup,
    trials: dict[tuple[str, str], pd.DataFrame],
    train_end: date = TRAIN_END,
    test_first: date = TEST_FIRST,
    test_end: date = TEST_END,
) -> pd.DataFrame:
    """Таблица (QID, B) на t0: признаки, цель `y`, лаг `tau`, `split` ∈ {train, test}."""
    info = first_events(sel)
    train_last = pd.Timestamp(train_end - timedelta(days=HORIZON))
    test_last = pd.Timestamp(test_end - timedelta(days=HORIZON))
    info["split"] = np.select(
        [
            info["t0"] <= train_last,
            (info["t0"] >= pd.Timestamp(test_first)) & (info["t0"] <= test_last),
        ],
        ["train", "test"],
        default="",
    )
    info = info[info["split"] != ""]

    rows = info.merge(pd.DataFrame({"b": list(COUNTRIES)}), how="cross")
    for c in COUNTRIES:  # страны-источники строк не порождают
        rows = rows[~((rows["b"] == c) & (rows[f"from_{c}"] == 1))]
    rows = rows.reset_index(drop=True)

    # окно присутствия B на 14 дней вперёд — полное
    ok = pd.concat(
        [co.window_ok(eligible[c]).rename("ok").rename_axis("t0").reset_index().assign(b=c)
         for c in COUNTRIES if c in eligible.columns],
        ignore_index=True,
    )  # fmt: skip
    ok["t0"] = ok["t0"].astype("datetime64[ns]")
    rows["t0"] = rows["t0"].astype("datetime64[ns]")
    rows = rows.merge(ok, on=["t0", "b"], how="left")
    rows = rows[rows["ok"].fillna(False).astype(bool)].drop(columns="ok")

    # события B того же QID: уже подтверждённое к t0 — строки нет; в окне цели — y = 1
    b_events = sel[["qid", "country_code", "day", "confirmed_day"]].rename(
        columns={"country_code": "b", "day": "e_day", "confirmed_day": "e_conf"}
    )
    mm = rows[["qid", "b", "t0", "d"]].merge(b_events, on=["qid", "b"])
    known = mm[mm["e_conf"] <= mm["t0"]][["qid", "b"]].drop_duplicates().assign(known=True)
    rows = rows.merge(known, on=["qid", "b"], how="left")
    rows = rows[rows["known"].isna()].drop(columns="known")
    in_window = (mm["e_day"] >= mm["t0"] + pd.Timedelta(days=1)) & (
        mm["e_day"] <= mm["t0"] + pd.Timedelta(days=HORIZON)
    )
    hit = mm[in_window].sort_values("e_day").drop_duplicates(["qid", "b"])
    hit = hit.assign(tau=(hit["e_day"] - hit["d"]).dt.days)[["qid", "b", "tau"]]
    rows = rows.merge(hit, on=["qid", "b"], how="left")
    rows["y"] = rows["tau"].notna().astype("int8")
    rows = rows.reset_index(drop=True)

    # просмотры и число разделов первой страны
    keys = pd.concat(
        [rows[["qid", "a", "d"]].rename(columns={"a": "country_code", "d": "day"}),
         rows[["qid", "a", "t0"]].rename(columns={"a": "country_code", "t0": "day"})],
        ignore_index=True,
    ).drop_duplicates()  # fmt: skip
    seen = lookup(keys).rename(columns={"views": "v", "n_projects": "np_"})
    at_d = seen.rename(
        columns={"day": "d", "country_code": "a", "v": "views_at_d", "np_": "n_projects_d"}
    )
    at_t = seen.rename(columns={"day": "t0", "country_code": "a", "v": "views_T"}).drop(
        columns="np_"
    )
    rows = rows.merge(at_d[["qid", "a", "d", "n_projects_d"]], on=["qid", "a", "d"], how="left")
    rows = rows.merge(at_t[["qid", "a", "t0", "views_T"]], on=["qid", "a", "t0"], how="left")
    rows["views_T"] = rows["views_T"].fillna(0).astype("float64")
    rows["n_projects_d"] = rows["n_projects_d"].fillna(1).astype("float64")
    rows["log_views_d"] = np.log1p(rows["views_d"].astype("float64"))
    rows["log_views_T"] = np.log1p(rows["views_T"])
    rows["growth"] = (rows["views_T"] + 1.0) / (rows["views_d"].astype("float64") + 1.0)

    rows = pd.concat([rows, corridor_features(rows, trials, train_end)], axis=1)
    for c in COUNTRIES:
        rows[f"to_{c}"] = (rows["b"] == c).astype("int8")
    cols = (
        ["qid", "b", "split", "t0", "d", "y", "tau", "a", "n_origin"]
        + [f"from_{c}" for c in COUNTRIES]
        + [f"to_{c}" for c in COUNTRIES]
        + [
            "log_views_d",
            "log_views_T",
            "growth",
            "n_projects_d",
            "corr_p",
            "corr_n",
            "corr_tau_mean",
        ]
    )
    return rows[cols].sort_values(["t0", "qid", "b"], ignore_index=True)


def panel_lookup(data_dir: Path) -> PanelLookup:
    """Просмотры и число разделов из панели по ключам (qid, страна, день)."""

    def lookup(keys: pd.DataFrame) -> pd.DataFrame:
        frames = []
        months = keys["day"].dt.strftime("%Y-%m")
        for month, part in keys.groupby(months):
            path = qid_mod.panel_path(data_dir, str(month))
            if not path.is_file():
                continue
            panel = pd.read_parquet(
                path, columns=["day", "country_code", "qid", "views", "n_projects"]
            )
            panel["day"] = panel["day"].astype("datetime64[ns]")
            part = part.assign(day=part["day"].astype("datetime64[ns]"))
            frames.append(part.merge(panel, on=["qid", "country_code", "day"], how="inner"))
        cols = ["qid", "country_code", "day", "views", "n_projects"]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)

    return lookup


def samples_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "samples"


def main() -> int:
    data_dir = Settings.load().data_dir
    eligible, _ = ev.eligibility(data_dir, COUNTRIES)
    samples_dir(data_dir).mkdir(parents=True, exist_ok=True)
    lookup = panel_lookup(data_dir)
    ok = {c: co.window_ok(eligible[c]) for c in COUNTRIES}
    for key in [str(t) for t in ev.ABSOLUTE_THETAS] + ["rel90"]:
        sel = load_events(data_dir, key)
        clean = tr.select_events(
            tr.load_events(data_dir, key), "S1"
        )  # для коридоров — не общие события, как в шаге 4
        by_country = {c: g for c, g in clean.groupby("country_code")}
        trials = {
            (a, b): co.pair_trials(by_country[a], by_country[b], ok[b])
            for a in COUNTRIES
            for b in COUNTRIES
            if a != b and a in by_country and b in by_country
        }
        sample = build_samples(sel, eligible, lookup, trials)
        out = samples_dir(data_dir) / f"theta={key}.parquet"
        tmp = Path(str(out) + ".tmp")
        sample.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(out)
        by = sample.groupby("split")["y"].agg(["size", "mean"])
        line = f"θ={key}: строк {len(sample):,}; " + "; ".join(
            f"{s}: {int(r['size']):,} (y = {r['mean']:.2%})" for s, r in by.iterrows()
        )
        sys.stdout.write(line.replace(",", " ") + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
