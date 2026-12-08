"""Переходы между странами: событие того же QID в B через 1–14 дней после события в A (PIPELINE, шаг 4; протокол §2, ред. 3).

    python -m measure.transitions        # derived/transitions/theta=<θ>.parquet по всем порогам

Переход A → B — пара событий одного явления (QID): событие в A в день `day_a` и событие в B в день
`day_b`, `1 ≤ day_b − day_a ≤ 14`; `tau = day_b − day_a`. Берутся подтверждённые события (правило S1,
основное) и только не «общие»: событие, которое в тот же день случилось у этого QID в ≥ 2 странах,
не переход (< 24 ч — общая причина, протокол §2). Правило S0 (все кандидаты) — для сравнения.

Событие одного QID в одной стране повторяется не чаще раза в 29 дней (окно тишины 28 дней), поэтому
за 14 дней у A-события бывает не больше одного B-события того же QID, и пары однозначны.

Функции чистые: на входе таблицы событий (`measure.events`), на выходе таблицы переходов. Период и
присутствие страны здесь не проверяются — это делает `measure.corridors` при расчёте коридоров.

@invariant: события только читаются; пишется derived/transitions/theta=<θ>.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from collect.config import Settings
from measure import events as ev

MAX_LAG = 14
RULES = ("S1", "S0")
EVENT_COLUMNS = ["qid", "country_code", "day", "confirmed_day", "common_s0", "common_s1"]


def load_events(data_dir: Path, key: str) -> pd.DataFrame:
    """Все события порога `key` (все месяцы) с признаками подтверждения и общего события."""
    files = sorted(ev.theta_dir(data_dir, key).glob("month=*.parquet"))
    if not files:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.concat([pd.read_parquet(f, columns=EVENT_COLUMNS) for f in files], ignore_index=True)


def select_events(events: pd.DataFrame, rule: str = "S1") -> pd.DataFrame:
    """События для переходов по правилу: S1 — подтверждённые и не общие, S0 — все кандидаты, не общие."""
    if rule not in RULES:
        raise ValueError(f"правило {rule!r}: ожидается одно из {RULES}")
    if rule == "S1":
        keep = events["confirmed_day"].notna() & ~events["common_s1"]
    else:
        keep = ~events["common_s0"]
    return events[keep][["qid", "country_code", "day", "confirmed_day"]].reset_index(drop=True)


def transitions_between(ev_a: pd.DataFrame, ev_b: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Переходы A → B: `qid, a, b, day_a, day_b, tau` (события уже отобраны `select_events`)."""
    left = ev_a[["qid", "day"]].rename(columns={"day": "day_a"})
    right = ev_b[["qid", "day"]].rename(columns={"day": "day_b"})
    merged = left.merge(right, on="qid")
    tau = (merged["day_b"] - merged["day_a"]).dt.days
    out = merged[(tau >= 1) & (tau <= MAX_LAG)].copy()
    out["tau"] = tau[out.index].astype("int16")
    out.insert(1, "a", a)
    out.insert(2, "b", b)
    return out[["qid", "a", "b", "day_a", "day_b", "tau"]].reset_index(drop=True)


def all_transitions(events: pd.DataFrame, rule: str = "S1") -> pd.DataFrame:
    """Переходы по всем направленным парам стран, встречающихся в событиях."""
    sel = select_events(events, rule)
    by_country = {c: g for c, g in sel.groupby("country_code")}
    frames = [
        transitions_between(by_country[a], by_country[b], a, b)
        for a in by_country
        for b in by_country
        if a != b
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def transitions_dir(data_dir: Path) -> Path:
    return data_dir / "derived" / "transitions"


def main() -> int:
    data_dir = Settings.load().data_dir
    transitions_dir(data_dir).mkdir(parents=True, exist_ok=True)
    keys = [str(t) for t in ev.ABSOLUTE_THETAS] + ["rel90"]
    for key in keys:
        tr = all_transitions(load_events(data_dir, key), "S1")
        out = transitions_dir(data_dir) / f"theta={key}.parquet"
        tmp = Path(str(out) + ".tmp")
        tr.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(out)
        sys.stdout.write(f"θ={key}: переходов (S1) {len(tr):,}\n".replace(",", " "))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
