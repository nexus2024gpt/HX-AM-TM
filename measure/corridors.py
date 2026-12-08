"""Коридоры: проверка «A → B есть» по обучающему периоду — биномиальный тест и поправка Холма (PIPELINE, шаг 4; протокол ред. 3, §14.6).

    python -m measure.corridors     # derived/corridors/theta=<θ>.parquet по всем порогам, сводка

Для направленной пары (A, B) и каждого A-события (QID, день d) — «испытания» — считаем, было ли у
**того же QID** событие в B через 1–14 дней (`k` попаданий из `n` испытаний; частота `p_ab = k / n`).
Нулевая частота `p0` — вероятность того же самого для **случайного дня присутствия B**: для QID
доля стартовых дней t обучения, у которых в окне [t + 1, t + 14] есть B-событие этого QID, усреднённая
по испытаниям. Так отделяется «после A» от «просто популярное явление, которое и без A бывает в B».
Тест — односторонний биномиальный: `P(K ≥ k)` при `Binomial(n, p0)`; он консервативен (дисперсия
суммы разных вероятностей не больше биномиальной при том же среднем). Поправка Холма — на все
направленные пары таблицы (при 7 странах — 42); `status = "corridor"` при `p_holm < ALPHA`.

Условия, которые делают испытание честным:
  - A-событие и окно B [d + 1, d + 14] целиком в обучающем периоде; подтверждение B-события тоже
    не позже его конца (последний старт — `train_end − 16`: 14 дней окна + 2 дня подтверждения);
  - B в каждый из 14 дней окна «присутствует» (окно присутствия полное, `measure.events.eligibility`),
    иначе событие там не могло случиться, и испытание не по делу;
  - события — подтверждённые (S1) и не общие; правило S0 — для сравнения.

При сотнях тысяч испытаний p-значение почти всегда ничтожно: статус «corridor» говорит «после события в A
событие того же QID в B бывает чаще, чем в случайный день», а не «сильная» и не «направленная». Этот тест
не отличает направление от общей волны тем: в обе стороны частота повышена. Поэтому **информативно**
(в статус не входит, протокол §14.6 его не меняет) считается направленность: среди пар событий одного
QID в A и B с лагом 1–14 дней доля тех, где первым было A, — `dir_share = trans_ab / (trans_ab +
trans_ba)`, и односторонний биномиальный тест на 0,5 (`p_dir`). Для сравнения пар служат
`lift = p_ab / p0` и `dir_share`.

@invariant: события и присутствие только читаются; период обучения закрыт — данные после `train_end` не
используются ни в испытаниях, ни в нулевой частоте
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from collect.config import Settings
from measure import events as ev
from measure import transitions as tr

ALPHA = 0.05
TRAIN_FIRST = date(2023, 2, 6)
TRAIN_END = date(2024, 12, 31)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Скорректированные p-значения по Холму–Бонферрони (шаговый метод, монотонные, не больше 1)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def window_ok(eligible: pd.Series, lag: int = tr.MAX_LAG) -> pd.Series:
    """`ok[t]`: страна годна для событий во все дни t + 1 … t + lag (день t сам не входит)."""
    cum = np.concatenate([[0], np.cumsum(eligible.to_numpy(dtype=int))])
    n = len(eligible)
    ok = np.zeros(n, dtype=bool)
    for t in range(n - lag):
        ok[t] = cum[t + 1 + lag] - cum[t + 1] == lag
    return pd.Series(ok, index=eligible.index)


def pair_stats(
    ev_a: pd.DataFrame,
    ev_b: pd.DataFrame,
    ok_b: pd.Series,
    train_first: date = TRAIN_FIRST,
    train_end: date = TRAIN_END,
) -> dict[str, float]:
    """Испытания и нулевая частота для направления A → B (события уже отобраны `select_events`)."""
    cal = ok_b.index
    origin = cal[0]
    last_start = pd.Timestamp(train_end - timedelta(days=tr.MAX_LAG + ev.CONFIRM_DAYS))
    start_ok = ok_b.to_numpy() & (cal >= pd.Timestamp(train_first)) & (cal <= last_start)
    cum_t = np.concatenate(
        [[0], np.cumsum(start_ok.astype(np.int64))]
    )  # cum_t[i] = стартов среди дней < i
    n_starts = int(start_ok.sum())
    empty = {"n": 0, "k": 0, "p_ab": np.nan, "p0": np.nan, "lift": np.nan, "p_value": 1.0,
             "tau_median": np.nan, "tau_iqr": np.nan}  # fmt: skip
    if n_starts == 0:
        return empty

    def idx(days: pd.Series) -> np.ndarray:
        return ((days.astype("datetime64[ns]") - origin).dt.days).to_numpy()

    # B-события, видимые в обучении: подтверждение не позже train_end
    eb = ev_b[ev_b["day"] <= pd.Timestamp(train_end - timedelta(days=ev.CONFIRM_DAYS))].copy()
    eb["i"] = idx(eb["day"])
    eb = eb[(eb["i"] >= 1) & (eb["i"] < len(cal))]
    lo = np.maximum(eb["i"].to_numpy() - tr.MAX_LAG, 0)
    eb["cover"] = cum_t[eb["i"].to_numpy()] - cum_t[lo]  # стартовых дней t с этим событием в окне
    pi = eb.groupby("qid")["cover"].sum() / n_starts

    # A-испытания: событие A в стартовый день
    ea = ev_a.copy()
    ea["i"] = idx(ea["day"])
    ea = ea[(ea["i"] >= 0) & (ea["i"] < len(cal))]
    ea = ea[start_ok[ea["i"].to_numpy()]]
    n = len(ea)
    if n == 0:
        return empty
    p0 = float(ea["qid"].map(pi).fillna(0.0).mean())

    hit = ea[["qid", "i"]].merge(eb[["qid", "i"]].rename(columns={"i": "ib"}), on="qid")
    lag = hit["ib"] - hit["i"]
    hit = hit[(lag >= 1) & (lag <= tr.MAX_LAG)]
    k = len(hit.drop_duplicates(["qid", "i"]))
    p_ab = k / n
    pv = binomtest(k, n, min(max(p0, 1e-12), 1 - 1e-12), alternative="greater").pvalue
    taus = (hit["ib"] - hit["i"]).to_numpy()
    return {
        "n": n, "k": k, "p_ab": p_ab, "p0": p0,
        "lift": p_ab / p0 if p0 > 0 else np.nan, "p_value": float(pv),
        "tau_median": float(np.median(taus)) if len(taus) else np.nan,
        "tau_iqr": float(np.subtract(*np.percentile(taus, [75, 25]))) if len(taus) else np.nan,
    }  # fmt: skip


def pair_trials(
    ev_a: pd.DataFrame,
    ev_b: pd.DataFrame,
    ok_b: pd.Series,
    train_first: date = TRAIN_FIRST,
    train_end: date = TRAIN_END,
) -> pd.DataFrame:
    """Испытания пары A → B по дням: `day` (день A-события), `hit`, `tau` (лаг попадания, иначе NaN).

    Те же испытания, что в `pair_stats`, но списком — из него `explain.features` берёт частоту
    коридора **на любой момент** (только закрытые и подтверждённые испытания до него), чтобы признак
    обучающей строки не видел её будущего. Испытание годится, если A-событие в обучении, окно B
    [d + 1, d + 14] присутствует целиком и подтверждение B-события не позже конца обучения.
    """
    cal = ok_b.index
    origin = cal[0]
    last_start = pd.Timestamp(train_end - timedelta(days=tr.MAX_LAG + ev.CONFIRM_DAYS))
    start_ok = ok_b.to_numpy() & (cal >= pd.Timestamp(train_first)) & (cal <= last_start)
    cutoff = pd.Timestamp(train_end - timedelta(days=ev.CONFIRM_DAYS))
    ea = ev_a.copy()
    ea["i"] = (ea["day"].astype("datetime64[ns]") - origin).dt.days
    ea = ea[(ea["i"] >= 0) & (ea["i"] < len(cal))]
    ea = ea[start_ok[ea["i"].to_numpy()]][["qid", "day", "i"]]
    eb = ev_b[ev_b["day"] <= cutoff][["qid", "day"]].copy()
    eb["ib"] = (eb["day"].astype("datetime64[ns]") - origin).dt.days
    hit = ea.merge(eb[["qid", "ib"]], on="qid")
    lag = hit["ib"] - hit["i"]
    hit = hit[(lag >= 1) & (lag <= tr.MAX_LAG)].assign(tau=lag).drop_duplicates(["qid", "i"])
    out = ea.merge(hit[["qid", "i", "tau"]], on=["qid", "i"], how="left")
    out["hit"] = out["tau"].notna()
    out["tau"] = out["tau"].astype(float)
    return out[["day", "hit", "tau"]].sort_values("day", ignore_index=True)


def corridor_table(
    events: pd.DataFrame,
    eligible: pd.DataFrame,
    rule: str = "S1",
    train_first: date = TRAIN_FIRST,
    train_end: date = TRAIN_END,
) -> pd.DataFrame:
    """Таблица по всем направленным парам: n, k, p_ab, p_ba, lift, τ, p-значение, Холм, статус."""
    sel = tr.select_events(events, rule)
    by_country = {c: g for c, g in sel.groupby("country_code") if c in eligible.columns}
    ok = {c: window_ok(eligible[c]) for c in by_country}
    stats = {
        (a, b): pair_stats(by_country[a], by_country[b], ok[b], train_first, train_end)
        for a in by_country
        for b in by_country
        if a != b
    }
    cutoff = pd.Timestamp(train_end - timedelta(days=ev.CONFIRM_DAYS))
    seen = {c: g[g["day"] <= cutoff] for c, g in by_country.items()}
    trans = {(a, b): len(tr.transitions_between(seen[a], seen[b], a, b)) for (a, b) in stats}
    rows = []
    for (a, b), s in stats.items():
        back = stats[(b, a)]
        n_ab, n_ba = trans[(a, b)], trans[(b, a)]
        both = n_ab + n_ba
        p_dir = binomtest(n_ab, both, 0.5, alternative="greater").pvalue if both else 1.0
        rows.append({
            "a": a, "b": b, "rule": rule, "n_a": s["n"], "k_ab": s["k"], "p_ab": s["p_ab"],
            "p0": s["p0"], "lift": s["lift"], "p_ba": back["p_ab"],
            "tau_median": s["tau_median"], "tau_iqr": s["tau_iqr"], "p_value": s["p_value"],
            "trans_ab": n_ab, "trans_ba": n_ba, "dir_share": n_ab / both if both else np.nan,
            "p_dir": float(p_dir),
        })  # fmt: skip
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p_value"].tolist()) if len(table) else []
    table["status"] = np.where(table["p_holm"] < ALPHA, "corridor", "no")
    return table.sort_values("lift", ascending=False, ignore_index=True)


def corridors_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "corridors"


def main() -> int:
    data_dir = Settings.load().data_dir
    eligible, _ = ev.eligibility(data_dir, ev.PROTOCOL_COUNTRIES)
    corridors_dir(data_dir).mkdir(parents=True, exist_ok=True)
    keys = [str(t) for t in ev.ABSOLUTE_THETAS] + ["rel90"]
    found: dict[str, set[tuple[str, str]]] = {}
    for key in keys:
        table = corridor_table(tr.load_events(data_dir, key), eligible, "S1")
        out = corridors_dir(data_dir) / f"theta={key}.parquet"
        tmp = Path(str(out) + ".tmp")
        table.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(out)
        found[key] = {(r.a, r.b) for r in table.itertuples() if r.status == "corridor"}
        sys.stdout.write(f"θ={key}: пар {len(table)}, коридоров {len(found[key])}\n")
        sys.stdout.flush()
    stable = set.intersection(*found.values()) if found else set()
    sys.stdout.write(f"коридоров при всех порогах: {len(stable)} из {len(table)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
