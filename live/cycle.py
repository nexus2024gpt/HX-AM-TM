"""Один цикл живого журнала: загрузка новых дней → прогнозы на новые t0 → исходы закрытых окон (0003, §3–5).

    python -m live.cycle             # по запросу владельца; машина не всегда активна, планировщика нет

Порядок:

1. Новые дни источника загружаются (`collect.wikimedia`). Последний день в индексе источника (`source_max_day`)
   запрашивается ещё раз **прямо перед записью** прогнозов.
2. Покрытие, присутствие, панель и события строятся заново по окну журнала (с 01.06.2026, `live.window`);
   события — правила 0002 и θ_c обучения 0002 (`derived/p0002/events/thresholds.json`).
3. Для каждого порога и каждого нового дня D (после последнего обработанного; при первом запуске — только
   последний загруженный день) — эпизоды нового явления с t0 = D и строки (QID, B) как в 0002. Присутствие B в
   окне цели в момент прогноза неизвестно и не проверяется; оно записывается вместе с исходом (`b_present`).
4. Модель 0002 **заморожена**: подгоняется заново по выборке обучения 0002 (тот же код, те же данные) и сверяется
   с коэффициентами прогона `p0002r2-6bd9508-theta<θ>`. Не совпала — отказ. Частота коридора — по испытаниям
   обучения 0002 (заморожена на 30.06.2025, как на проверке).
5. Прогнозы пишутся в Postgres (`ledger.store`); `ex_ante` = день t0 + 1 ещё не опубликован в момент записи.
6. Исход проставляется, когда окно цели и подтверждение закрыты (t0 + 16 ≤ последний загруженный день).

@invariant: резерв 01.01–31.05.2026 не читается; прогноз пишется один раз и не меняется
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from forecast import run as rn
from identity import qid as qid_mod
from ledger import store
from live import window as win
from measure import corridors as co
from measure import events as ev
from measure import transitions as tr
from p0002 import bounds as bd
from p0002 import events as pe
from p0002 import lock
from p0002 import model as md
from p0002 import sample as sp

PROTOCOL = "0002r2"
MODEL_SHA = "6bd9508"
HORIZON = sp.HORIZON
REBUILD_MONTHS = 2
COEF_TOL = 1e-8


def model_ref(key: str) -> str:
    return f"p0002r2-{MODEL_SHA}-theta{key}"


# ---------- события окна ----------


def events_path(data_dir: Path, key: str, month: str) -> Path:
    return win.live_dir(data_dir) / "events" / f"theta={key}" / f"month={month}.parquet"


def build_events(
    data_dir: Path, month: str, thetas: Mapping, eligible: pd.DataFrame, last: date
) -> None:
    days = qid_mod.month_days(month)
    rows = win.load_panel(
        data_dir, days[0] - timedelta(days=ev.WINDOW), min(days[-1] + timedelta(days=2), last)
    )
    for key, theta in thetas.items():
        found = ev.find_events(rows, theta, eligible)
        found = found[
            (found["day"] >= pd.Timestamp(days[0]))
            & (found["day"] <= pd.Timestamp(min(days[-1], last)))
        ]
        found = ev.add_common_flags(found)
        found["qid"] = "Q" + found["qid"].astype(str)
        qid_mod.write_atomic(found, events_path(data_dir, key, month))


def load_events(data_dir: Path, key: str, last: date) -> pd.DataFrame:
    """События окна журнала (все кандидаты) до `last`; qid — целое."""
    files = [events_path(data_dir, key, m) for m in win.months(last)]
    frames = [pd.read_parquet(f) for f in files if f.is_file()]
    if not frames:
        return pd.DataFrame(columns=["qid", "country_code", "day", "views", "confirmed_day"])
    out = pd.concat(frames, ignore_index=True)
    out = out[out["day"] <= pd.Timestamp(last)].copy()
    out.loc[out["confirmed_day"] > pd.Timestamp(last), "confirmed_day"] = pd.NaT
    out["qid"] = out["qid"].str.slice(1).astype("int64")
    out["day"] = out["day"].astype("datetime64[ns]")
    out["confirmed_day"] = out["confirmed_day"].astype("datetime64[ns]")
    return out.reset_index(drop=True)


# ---------- замороженные части 0002 ----------


def frozen_trials(data_dir: Path, key: str) -> dict:
    """Испытания коридоров обучения 0002 (до 30.06.2025) — частота коридора заморожена, как на проверке."""
    events = tr.select_events(pe.load_events(data_dir, key, bd.TRAIN_CUTOFF), "S1")
    events["qid"] = events["qid"].str.slice(1).astype("int64")
    events["day"] = events["day"].astype("datetime64[ns]")
    eligible = pe.eligibility(bd.read_presence(data_dir, bd.TRAIN_CUTOFF))
    ok = {c: co.window_ok(eligible[c]) for c in bd.COUNTRIES}
    by = {c: g for c, g in events.groupby("country_code")}
    return {(a, b): co.pair_trials(by[a], by[b], ok[b], bd.DATA_FIRST, bd.TRAIN_CUTOFF)
            for a in bd.COUNTRIES for b in bd.COUNTRIES if a != b and a in by and b in by}  # fmt: skip


def frozen_train(data_dir: Path, key: str) -> pd.DataFrame:
    """Выборка обучения 0002 — та самая, чей хэш записан в замке периода 0002."""
    path = sp.samples_dir(data_dir) / f"theta={key}_train.parquet"
    if rn.sha256_file(path) != lock.read(data_dir)["train_sha256"][key]:
        raise RuntimeError(
            f"выборка обучения θ={key} изменилась после открытия 0002: это уже не модель 0002"
        )
    return pd.read_parquet(path)


def check_frozen(info: dict, data_dir: Path, key: str) -> None:
    """Подогнанная модель совпадает с моделью прогона 0002 — иначе это не модель 0002."""
    ref = json.loads(
        (data_dir / "runs" / model_ref(key) / "model.json").read_text(encoding="utf-8")
    )
    for variant, coefs in ref.items():
        got = info["coefficients"][variant]
        bad = [n for n, v in coefs.items() if abs(got[n] - v) > COEF_TOL]
        if bad:
            raise RuntimeError(
                f"модель θ={key} ({variant}) не совпала с {model_ref(key)}: {bad[:5]}"
            )


# ---------- прогноз и исход ----------


def scan_previous(data_dir: Path, theta, keys: pd.DataFrame, last: date) -> pd.DataFrame:
    carry = pd.Series(dtype="float64")
    out = []
    month_of = (sp.EPOCH + pd.to_timedelta(keys["di"], unit="D")).dt.strftime("%Y-%m")
    for month in win.months(last):
        days = qid_mod.month_days(month)
        rows = win.load_panel(data_dir, days[0], min(days[-1], last))
        act, carry = sp.previous_active(sp.active_days(rows, theta), carry)
        out.append(keys[month_of == month].merge(act, on=["qid", "di"], how="left"))
    return pd.concat(out, ignore_index=True) if out else keys.assign(prev=np.nan)


def forecast_rows(
    data_dir: Path, theta, t0_days: list[date], last: date, events: pd.DataFrame, present: pd.DataFrame,
    sizes: pd.DataFrame, trials: dict,
) -> pd.DataFrame:  # fmt: skip
    """Строки (QID, B) эпизодов с t0 ∈ `t0_days`; присутствие B в окне цели не проверяется (неизвестно)."""
    conf = events[events["confirmed_day"].notna()]
    wanted = pd.DatetimeIndex(pd.to_datetime(t0_days))
    starts = conf[conf["confirmed_day"].isin(wanted)][["qid", "day"]].drop_duplicates()
    subset = conf.merge(starts, on=["qid", "day"])
    if subset.empty:
        return pd.DataFrame()
    keys = pd.DataFrame(
        {"qid": subset["qid"], "di": (subset["day"] - sp.EPOCH).dt.days}
    ).drop_duplicates()
    prev = scan_previous(data_dir, theta, keys, last)
    info = sp.episode_info(subset, prev, sp.silence_window_ok(present))
    info = info[info["t0"].isin(wanted)]
    if info.empty:
        return pd.DataFrame()
    future = pd.date_range(
        wanted.min(), pd.Timestamp(last) + pd.Timedelta(days=HORIZON + 1), freq="D"
    )
    assumed = pd.DataFrame(True, index=future, columns=list(bd.COUNTRIES))
    return sp.sample_rows(info, conf, assumed, win.panel_lookup(data_dir), trials, sizes,
                          {"live": (min(t0_days), max(t0_days))}, bd.TRAIN_CUTOFF)  # fmt: skip


def outcomes(
    open_rows: pd.DataFrame, events: pd.DataFrame, eligible: pd.DataFrame, last: date
) -> list[tuple]:
    """Исходы открытых прогнозов: (id, y, tau, b_present, last)."""
    if open_rows.empty:
        return []
    o = open_rows.assign(qid_i=open_rows["qid"].str.slice(1).astype("int64"),
                         d=pd.to_datetime(open_rows["d"]), t0=pd.to_datetime(open_rows["t0"]))  # fmt: skip
    conf = events[events["confirmed_day"].notna()][["qid", "country_code", "day"]]
    m = o.merge(
        conf.rename(columns={"qid": "qid_i", "country_code": "b", "day": "e_day"}),
        on=["qid_i", "b"],
        how="left",
    )
    hit = m[(m["e_day"] >= m["d"]) & (m["e_day"] >= m["t0"] + pd.Timedelta(days=1))
            & (m["e_day"] <= m["t0"] + pd.Timedelta(days=HORIZON))]  # fmt: skip
    first = hit.sort_values("e_day").drop_duplicates("id").set_index("id")["e_day"]
    ok = {c: co.window_ok(eligible[c]) for c in bd.COUNTRIES}
    out = []
    for r in o.itertuples():
        e_day = first.get(r.id)
        y = int(e_day is not None and not pd.isna(e_day))
        tau = int((e_day - r.d).days) if y else None
        b_present = bool(ok[r.b].get(r.t0, False))
        out.append((int(r.id), y, tau, b_present, last))
    return out


def source_max_day(user_agent: str) -> date:
    with wm.make_client(user_agent) as client:
        html = wm.fetch_bytes(client, wm.BASE_URL)
    if html is None:
        raise RuntimeError("индекс источника недоступен")
    return max(wm.parse_index(html.decode("utf-8", "replace")))


def last_loaded(data_dir: Path) -> date:
    return max(
        date.fromisoformat(d) for d, r in wm.read_manifest(data_dir).items() if r.status == "ok"
    )


def run_cycle() -> str:
    settings = Settings.load()
    data_dir = settings.data_dir
    sha, dirty = rn.git_state()
    if dirty:
        raise RuntimeError("дерево git не чистое: прогноз привязан к коммиту кода")
    src = source_max_day(settings.user_agent)
    if src > last_loaded(data_dir):
        wm.run(last_loaded(data_dir) + timedelta(days=1), src, workers=3)
    last = last_loaded(data_dir)
    win.check_day(last)

    cov = win.coverage(data_dir, last)
    present = win.presence(data_dir, cov, last)
    eligible = pe.eligibility(present)
    sizes = sp.country_sizes(cov, present)
    all_months = win.months(last)
    for month in all_months:
        if month in all_months[-REBUILD_MONTHS:] or not win.panel_path(data_dir, month).is_file():
            win.build_panel_month(data_dir, month)
    thetas = pe.all_thetas(pe.thresholds(data_dir))
    for month in all_months:
        missing = any(not events_path(data_dir, k, month).is_file() for k in thetas)
        if month in all_months[-REBUILD_MONTHS:] or missing:
            build_events(data_dir, month, thetas, eligible, last)

    loaded = set(win.ok_days(data_dir, last))
    lines = [f"последний загруженный день {last}; в источнике {src}"]
    with store.connect() as conn:
        store.migrate(conn)
        for key in bd.KEYS:
            done = store.processed(conn, key)
            first = max(done) + timedelta(days=1) if done else last
            todo = [first + timedelta(n) for n in range((last - first).days + 1)]
            todo = [d for d in todo if d in loaded]
            events = load_events(data_dir, key, last)
            if todo:
                rows = forecast_rows(
                    data_dir,
                    thetas[key],
                    todo,
                    last,
                    events,
                    present,
                    sizes,
                    frozen_trials(data_dir, key),
                )
                train = frozen_train(data_dir, key)
                if len(rows):
                    preds, info = md.predict_all(rows, train, bd.TRAIN_T0_LAST)
                    check_frozen(info, data_dir, key)
                    preds = preds.assign(protocol=PROTOCOL, model_ref=model_ref(key), code_sha=sha, theta=key,
                                         horizon_last=preds["t0"] + pd.Timedelta(days=HORIZON),
                                         source_max_day=source_max_day(settings.user_agent))  # fmt: skip
                    store.insert_forecasts(conn, preds)
                counts = (
                    rows.groupby(rows["t0"].dt.date).size() if len(rows) else pd.Series(dtype=int)
                )
                for d in todo:
                    store.mark_processed(conn, key, d, int(counts.get(d, 0)), src, sha)
                conn.commit()
                lines.append(
                    f"θ={key}: дней {len(todo)} ({todo[0]}…{todo[-1]}), прогнозов {len(rows)}"
                )
            res = outcomes(store.open_forecasts(conn, key, last), events, eligible, last)
            store.insert_outcomes(conn, res)
            conn.commit()
            lines.append(f"θ={key}: исходов проставлено {len(res)}")
    return "\n".join(lines)


def main() -> int:
    sys.stdout.write(run_cycle() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
