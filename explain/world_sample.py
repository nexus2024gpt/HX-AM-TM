"""Выборка «эпизод × страна-цель» среды «мир» и признак I2 «связь со страной» — разведка К13 (уровень 3).

    python -m explain.world_sample                 # θ = 90: выборка, прирост информации I2, запись в журнал проверок
    python -m explain.world_sample --no-journal

**Строка** — (эпизод, страна-цель B): эпизод с подтверждённым стартом (`t0`), B — полностью видимая страна
(класс `full`), не страна старта, **наблюдаемая все 14 дней после t0** (иначе «не пришло» ничего не значит,
TM-5). Исход `y` — явление пришло в B за 1–14 дней (`out_countries_14` реестра). Эпизоды — случайная выборка
`N_EPISODES` (зерно 0): все 0,75 млн × 44 цели не помещаются в память логистической модели.

**Признаки базы** (известны в t0): логит доли переходов в B на обучающей части (размер и «восприимчивость»
цели — вместо 44 фиктивных столбцов), число стран старта, log просмотров в день старта.
**I2** (концепция §6.1): `i2_own` — у явления P17, P27 или P495 = B; `i2_neighbor` — то же для соседа B по P47
(`countries.links`), если не `i2_own`.

**Оговорка §5.2.** Свойства Wikidata — выгрузка «на сегодня» (10–11.12.2026), не на t0: замер
`trends.wikidata_asof` — утечка P27 у 4,0 %, P17 у 2,0 % элементов. Поэтому это разведка; на ступени проверки I2
берётся по мере, выбранной в протоколе (BACKLOG «Свойства Wikidata „на сегодня“»).

Прирост — `measure.info_gain`: база против база + I2, обучение — t0 до `TEST_FROM`, проверка — с него (оба
отрезка внутри обучения A, 2023–2025; это деление разведки, а не отложенный период). Блоки — недели t0.

@invariant: исход (`out_*`) — только в `y`, не в признаках; доля переходов цели считается только по обучающей части
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import read_env
from countries import links as cl
from measure import harness
from measure.info_gain import GainData
from trends import wikidata as wd
from trends.registry import MAX_LAG, registry_path
from world import events as wev
from world import scope

#: Эпизодов в выборке: 50 000 × ~44 цели ≈ 2 млн строк — модель и бутстреп за минуты, в памяти < 1 ГБ.
N_EPISODES = 50_000
SEED = 0
#: Деление разведки по времени: обучение — t0 в 2023–2024, проверка — 2025 (внутри обучения A).
TEST_FROM = date(2025, 1, 1)
LINK_PROPS = ("P17", "P27", "P495")


def sample_path(data_dir: Path, theta: int) -> Path:
    return scope.world_dir(data_dir) / "samples" / f"i2_theta={theta}.parquet"


def observed_ahead(present: pd.DataFrame, horizon: int = MAX_LAG) -> pd.DataFrame:
    """Для дня t — страна присутствовала во все дни t+1…t+horizon."""
    full = present.astype(int).rolling(horizon).min().shift(-horizon)
    return full.fillna(0).astype(bool)


def rows(episodes: pd.DataFrame, targets: tuple[str, ...], ahead: pd.DataFrame) -> pd.DataFrame:
    """Строки (эпизод, цель) с исходом; цели вне наблюдения отброшены."""
    ep = episodes.reset_index(drop=True)
    starts = ep["t0_countries"].str.split(",")
    reached = ep["out_countries_14"].fillna("").str.split(",")
    frames = []
    for b in targets:
        keep = ~starts.map(lambda s, b=b: b in s)
        obs = ahead[b].reindex(ep["t0"]).to_numpy() if b in ahead else np.zeros(len(ep), bool)
        keep &= obs
        sub = ep[keep][["qid", "t0", "t0_n_countries", "t0_views_max"]].copy()
        sub["target"] = b
        sub["y"] = reached[keep].map(lambda r, b=b: b in r).astype(int).to_numpy()
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def add_i2(
    table: pd.DataFrame, claims: pd.DataFrame, qids: dict[str, str], neigh: dict[str, set[str]]
) -> pd.DataFrame:
    """`i2_own`, `i2_neighbor` по свойствам связи со страной."""
    iso_of = {q: iso for iso, q in qids.items()}
    link = claims[claims["prop"].isin(LINK_PROPS)]
    linked = link.assign(iso=link["value"].map(iso_of)).dropna(subset=["iso"])
    by_qid = linked.groupby("qid")["iso"].agg(set)
    sets = table["qid"].map(by_qid)
    own = [isinstance(s, set) and t in s for s, t in zip(sets, table["target"], strict=True)]
    near = [
        isinstance(s, set) and bool(s & neigh.get(t, set()))
        for s, t in zip(sets, table["target"], strict=True)
    ]
    out = table.copy()
    out["i2_own"] = np.array(own, dtype=int)
    out["i2_neighbor"] = np.array(near, dtype=int) * (1 - out["i2_own"])
    return out


def gain_data(table: pd.DataFrame) -> GainData:
    train = (pd.to_datetime(table["t0"]) < pd.Timestamp(TEST_FROM)).to_numpy()
    rate = table[train].groupby("target")["y"].mean().clip(1e-5, 1 - 1e-5)
    logit = np.log(rate / (1 - rate))
    x_base = np.column_stack([
        table["target"].map(logit).fillna(logit.min()).to_numpy(),
        table["t0_n_countries"].to_numpy(float),
        np.log1p(table["t0_views_max"].to_numpy(float)),
    ])  # fmt: skip
    x_add = table[["i2_own", "i2_neighbor"]].to_numpy(float)
    week = pd.to_datetime(table["t0"]).dt.to_period("W").astype(str).to_numpy()
    return GainData(x_base, x_add, table["y"].to_numpy(), train, week)


def record(est: harness.Estimate, theta: int, n_rows: int, positives: int) -> None:
    from ledger import checks as ck
    from ledger.store import connect

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    with connect() as conn:
        ck.record(conn, ck.Check(
            protocol="razvedka-02", hypothesis="I2 сверх базы (К13, внутренний резонанс)", level="3",
            family="explore", dataset=f"A world θ{theta} t0 2023-02..2025-12, выборка {N_EPISODES} эпизодов",
            measure="info_gain_bits", outcome="described", code_sha=sha, estimate=est.value,
            ci_low=est.ci_low, ci_high=est.ci_high,
            note=f"строк {n_rows}, переходов {positives}; Wikidata «на сегодня» — утечка P27 4 %, P17 2 % (§5.2)",
        ))  # fmt: skip
        conn.commit()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta", type=int, default=90)
    ap.add_argument("--no-journal", action="store_true")
    args = ap.parse_args(argv)
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    targets = scope.countries(data_dir, ("full",))
    reg = pd.read_parquet(registry_path(data_dir, args.theta))
    reg = reg[reg["t0"].notna()]
    rng = np.random.default_rng(SEED)
    episodes = reg.iloc[
        np.sort(rng.choice(len(reg), size=min(N_EPISODES, len(reg)), replace=False))
    ]
    ahead = observed_ahead(wev.presence_wide(data_dir, targets))
    table = rows(episodes, targets, ahead)
    links = pd.read_parquet(cl.links_path(data_dir))
    claims = pd.read_parquet(
        wd.wikidata_dir(data_dir) / "claims.parquet", filters=[("prop", "in", LINK_PROPS)]
    )
    table = add_i2(table, claims, cl.country_qids(links), cl.neighbors(links))
    path = sample_path(data_dir, args.theta)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    est = harness.get("info_gain").measure(gain_data(table))
    share = table.groupby("i2_own")["y"].mean()
    sys.stdout.write(
        f"{path}: строк {len(table)}, переходов {table['y'].sum()}; i2_own {table['i2_own'].mean():.2%}, "
        f"i2_neighbor {table['i2_neighbor'].mean():.2%}\n"
        f"доля переходов: без связи {share.get(0, float('nan')):.4%}, своя страна {share.get(1, float('nan')):.4%}\n"
        f"прирост информации I2: {est.value:.2e} бит/строку [{est.ci_low:.2e}; {est.ci_high:.2e}]\n"
    )
    if not args.no_journal:
        record(est, args.theta, len(table), int(table["y"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
