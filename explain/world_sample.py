"""Выборка «эпизод × страна-цель» среды «мир»: внутренний признак I2 против внешних — разведка К13 (уровень 3).

    python -m explain.world_sample                 # θ = 90: выборка, три прироста информации, запись в журнал проверок
    python -m explain.world_sample --no-journal

**Строка** — (эпизод, страна-цель B): эпизод с подтверждённым стартом (`t0`), B — полностью видимая страна
(класс `full`), не страна старта, **наблюдаемая все 14 дней после t0** (иначе «не пришло» ничего не значит,
TM-5). Исход `y` — явление пришло в B за 1–14 дней (`out_countries_14` реестра). Эпизоды — случайная выборка
`N_EPISODES` (зерно 0): все 0,75 млн × 44 цели не помещаются в память логистической модели.

**Три отрезка внутри обучения A** (деление разведки, не отложенный период): t0 до `FEATURE_TO` — только
частоты (цели и пар), в модель не входят; `FEATURE_TO`…`TEST_FROM` — подгонка; с `TEST_FROM` — проверка. Так
частоты не видят исхода строк, на которых модель учится и проверяется.

**База** (известна в t0): логит частоты переходов в B за период частот (размер и «восприимчивость» цели — вместо
44 фиктивных столбцов), число стран старта, log просмотров в день старта.

**Внутренние** (концепция §6.1): I2 — `i2_own` (у явления P17, P27 или P495 = B), `i2_neighbor` (то же для
соседа B по P47, `countries.links`, если не `i2_own`); I5 — `i5_share`, доля внимания B за неделю до t0 к
явлениям того же класса P31 (`explain.agenda`); I1 — `i1_lift`, лифт категории явления в повестке B за
неделю до t0; I4 — `i4`, предрасположенность B к категории за 2023 (период частот). I1 и I4 — если есть
разметка категорий (`trends.categories`); I3 — `i3_dated`, `i3_event` (`explain.event_link`), если выгружены
свойства дат и места.

**Внешние** (канал, концепция §6.2): `ext_corridor` — логит частоты переходов «страна старта → B» за период
частот, сжатой к общей эмпирическим Байесом (сила сжатия — методом моментов по разбросу пар, не «на глаз»,
TM-2); у общего старта — наибольшая по странам старта; `ext_contig` — страна старта — сосед B по P47;
`ext_language` — языковая близость старта и B (пересечение профилей потребления Википедии за 2023,
`countries.language_profile`; у общего старта — наибольшая).

Прирост — `measure.info_gain`, три сравнения: I2 сверх базы; внешние сверх базы; I2 сверх базы и внешних
(К13: несёт ли внутреннее информацию сверх внешнего). Блоки бутстрепа — недели t0.

**Оговорка §5.2.** Свойства Wikidata — выгрузка «на сегодня» (10–11.12.2026), не на t0: замер
`trends.wikidata_asof` — утечка P27 у 4,0 %, P17 у 2,0 % элементов. Поэтому это разведка; на ступени проверки I2
берётся по мере, выбранной в протоколе (BACKLOG «Свойства Wikidata „на сегодня“»).

@invariant: исход (`out_*`) — только в `y`; частоты считаются только по строкам периода частот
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
from countries import language_profile as lp
from countries import links as cl
from explain import agenda as ag
from explain import event_link as el
from measure import harness
from measure.info_gain import GainData
from trends import wikidata as wd
from trends.registry import MAX_LAG, registry_path
from world import events as wev
from world import scope

#: Эпизодов в выборке: 50 000 × ~44 цели ≈ 2 млн строк — модель и бутстреп за минуты, в памяти < 1 ГБ.
N_EPISODES = 50_000
SEED = 0
#: Деление разведки по времени (внутри обучения A): 2023 — частоты, 2024 — подгонка, 2025 — проверка.
FEATURE_TO = date(2024, 1, 1)
TEST_FROM = date(2025, 1, 1)
LINK_PROPS = ("P17", "P27", "P495")
BASE_COLS = ("base_target", "t0_n_countries", "log_views")
I2_COLS = ("i2_own", "i2_neighbor")
INTERNAL_COLS = (*I2_COLS, "i5_share")
EXT_COLS = ("ext_corridor", "ext_contig", "ext_language")


def sample_path(data_dir: Path, theta: int) -> Path:
    return scope.world_dir(data_dir) / "samples" / f"i2_theta={theta}.parquet"


def observed_ahead(present: pd.DataFrame, horizon: int = MAX_LAG) -> pd.DataFrame:
    """Для дня t — страна присутствовала во все дни t+1…t+horizon."""
    full = present.astype(int).rolling(horizon).min().shift(-horizon)
    return full.fillna(0).astype(bool)


def rows(episodes: pd.DataFrame, targets: tuple[str, ...], ahead: pd.DataFrame) -> pd.DataFrame:
    """Строки (эпизод, цель) с исходом; цели старта и вне наблюдения отброшены."""
    ep = episodes.reset_index(drop=True)
    starts = ep["t0_countries"].str.split(",")
    reached = ep["out_countries_14"].fillna("").str.split(",")
    frames = []
    for b in targets:
        keep = ~starts.map(lambda s, b=b: b in s)
        obs = ahead[b].reindex(ep["t0"]).to_numpy() if b in ahead else np.zeros(len(ep), bool)
        keep &= obs
        sub = ep[keep][["qid", "t0", "t0_countries", "t0_n_countries", "t0_views_max"]].copy()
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
    targets = table["target"]
    own = [isinstance(s, set) and t in s for s, t in zip(sets, targets, strict=True)]
    near = [
        isinstance(s, set) and bool(s & neigh.get(t, set()))
        for s, t in zip(sets, targets, strict=True)
    ]
    out = table.copy()
    out["i2_own"] = np.array(own, dtype=int)
    out["i2_neighbor"] = np.array(near, dtype=int) * (1 - out["i2_own"])
    return out


def add_i5(
    table: pd.DataFrame,
    p31: pd.DataFrame,
    universe: pd.Index,
    data_dir: Path,
    targets: tuple[str, ...],
) -> pd.DataFrame:
    """`i5_share` — доля внимания цели за неделю до t0 к явлениям того же (редкого) класса (`explain.agenda`)."""
    key_of = ag.rarest_class(p31, universe)
    out = table.assign(i5_class=table["qid"].map(key_of))
    keys = set(out["i5_class"].dropna())
    key_views, totals = ag.daily_key_views(ag.panel_months(data_dir), key_of, keys, targets)
    shares = ag.agenda(out, "i5_class", key_views, totals, len(targets))
    out = out.merge(
        shares[["target", "t0", "i5_class", "share"]], on=["target", "t0", "i5_class"], how="left"
    )
    out["i5_share"] = out["share"].fillna(0.0)  # нет класса с повесткой — близость не измерена, 0
    return out.drop(columns=["share"])


def categories_path(data_dir: Path, theta: int) -> Path:
    return scope.world_dir(data_dir) / "trends" / f"categories_theta={theta}.parquet"


def add_i1_i4(
    table: pd.DataFrame, cats: pd.DataFrame, data_dir: Path, targets: tuple[str, ...]
) -> pd.DataFrame:
    """I1 — лифт категории в повестке цели за неделю до t0; I4 — предрасположенность цели к категории за 2023.

    Категория явления — из разметки `trends.categories` (у явления с несколькими эпизодами — первого).
    Явление без категории — 0 у обоих (связь не измерена).
    """
    key_of = cats.dropna(subset=["category"]).sort_values("episode_start").drop_duplicates("qid")
    key_of = key_of.set_index("qid")["category"]
    out = table.assign(cat=table["qid"].map(key_of))
    key_views, totals = ag.daily_key_views(ag.panel_months(data_dir), key_of, set(key_of), targets)
    i1 = ag.agenda(out, "cat", key_views, totals, len(targets))
    i1["i1_lift"] = i1["share"] - i1["avg"]
    out = out.merge(i1[["target", "t0", "cat", "i1_lift"]], on=["target", "t0", "cat"], how="left")
    early = pd.Timestamp(FEATURE_TO)
    i4 = ag.predisposition(
        key_views[key_views["day"] < early], totals[totals["day"] < early], len(targets)
    )
    out = out.merge(
        i4.rename(columns={"country_code": "target", "key": "cat"}),
        on=["target", "cat"],
        how="left",
    )
    out["i1_lift"] = out["i1_lift"].fillna(0.0)
    out["i4"] = out["i4"].fillna(0.0)
    return out


def role(table: pd.DataFrame) -> np.ndarray:
    t0 = pd.to_datetime(table["t0"])
    return np.where(
        t0 < pd.Timestamp(FEATURE_TO),
        "feature",
        np.where(t0 < pd.Timestamp(TEST_FROM), "train", "test"),
    )


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def shrink(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Частоты k/n, сжатые к общей; сила сжатия — методом моментов (бета-биномиальный эмпирический Байес)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    m = k.sum() / n.sum()
    between = np.var(k / n) - np.mean(m * (1 - m) / n)
    if between <= 0:
        return np.full(
            len(k), m
        )  # разброс пар не больше биномиального — пары неотличимы от общей частоты
    strength = m * (1 - m) / between - 1
    return (k + strength * m) / (n + strength)


def corridor_rates(table: pd.DataFrame) -> tuple[pd.Series, float]:
    """Частоты пар «старт → цель» по строкам периода частот, сжатые эмпирическим Байесом; и общая частота."""
    feat = table[role(table) == "feature"]
    pairs = feat.assign(start=feat["t0_countries"].str.split(",")).explode("start")
    agg = pairs.groupby(["start", "target"])["y"].agg(["sum", "count"])
    rate = pd.Series(shrink(agg["sum"].to_numpy(), agg["count"].to_numpy()), index=agg.index)
    return rate, float(agg["sum"].sum() / agg["count"].sum())


def add_external(
    table: pd.DataFrame,
    neigh: dict[str, set[str]],
    lang: dict[tuple[str, str], float] | None = None,
    rates: tuple[pd.Series, float] | None = None,
) -> pd.DataFrame:
    """`ext_corridor`, `ext_contig`, `ext_language`; ставит `role`.

    Частоты пар — из строк периода частот самой таблицы или готовые (`rates`, например из выборки К13 для базы
    случаев).
    """
    out = table.copy()
    out["role"] = role(out)
    rate, prior = rates if rates is not None else corridor_rates(out)
    pairs = out.assign(start=out["t0_countries"].str.split(",")).explode("start")
    keys = list(zip(pairs["start"], pairs["target"], strict=True))
    pairs["corr"] = [rate.get(key, prior) for key in keys]
    pairs["contig"] = [s in neigh.get(b, set()) for s, b in keys]
    pairs["language"] = [(lang or {}).get(key, 0.0) for key in keys]
    agg = pairs.groupby(level=0).agg(
        corr=("corr", "max"), contig=("contig", "max"), language=("language", "max")
    )
    out["ext_corridor"] = _logit(agg["corr"].to_numpy())
    out["ext_contig"] = agg["contig"].astype(int).to_numpy()
    out["ext_language"] = agg["language"].to_numpy(float)
    return out


def gain_data(
    table: pd.DataFrame, add: tuple[str, ...], base_extra: tuple[str, ...] = ()
) -> GainData:
    """Строки подгонки и проверки; база — частота цели за период частот, старт, просмотры (+ `base_extra`)."""
    feat = table[table["role"] == "feature"]
    target_rate = feat.groupby("target")["y"].mean()
    target_logit = pd.Series(_logit(target_rate), index=target_rate.index)
    used = table[table["role"] != "feature"]
    cols = {
        "base_target": used["target"].map(target_logit).fillna(target_logit.min()).to_numpy(),
        "t0_n_countries": used["t0_n_countries"].to_numpy(float),
        "log_views": np.log1p(used["t0_views_max"].to_numpy(float)),
    }
    x_base = np.column_stack(
        [cols[c] for c in BASE_COLS] + [used[c].to_numpy(float) for c in base_extra]
    )
    x_add = used[list(add)].to_numpy(float)
    week = pd.to_datetime(used["t0"]).dt.to_period("W").astype(str).to_numpy()
    return GainData(x_base, x_add, used["y"].to_numpy(), (used["role"] == "train").to_numpy(), week)


def record(est: harness.Estimate, hypothesis: str, theta: int, n_rows: int, positives: int) -> None:
    from ledger import checks as ck
    from ledger.store import connect

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    with connect() as conn:
        ck.record(conn, ck.Check(
            protocol="razvedka-02", hypothesis=hypothesis, level="3", family="explore",
            dataset=f"A world θ{theta} t0 2023-02..2025-12, выборка {N_EPISODES} эпизодов",
            measure="info_gain_bits", outcome="described", code_sha=sha, estimate=est.value,
            ci_low=est.ci_low, ci_high=est.ci_high,
            note=f"строк {n_rows}, переходов {positives}; 2023 — частоты, 2024 — подгонка, 2025 — проверка; "
            "Wikidata «на сегодня» — утечка P27 4 %, P17 2 % (§5.2)",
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
    pick = np.sort(rng.choice(len(reg), size=min(N_EPISODES, len(reg)), replace=False))
    ahead = observed_ahead(wev.presence_wide(data_dir, targets))
    table = rows(reg.iloc[pick], targets, ahead)
    links = pd.read_parquet(cl.links_path(data_dir))
    claims = pd.read_parquet(
        wd.wikidata_dir(data_dir) / "claims.parquet", filters=[("prop", "in", (*LINK_PROPS, "P31"))]
    )
    neigh = cl.neighbors(links)
    lang = lp.closeness(pd.read_parquet(lp.profile_path(data_dir)))
    table = add_external(add_i2(table, claims, cl.country_qids(links), neigh), neigh, lang)
    internal = INTERNAL_COLS
    cat_file = categories_path(data_dir, args.theta)
    if cat_file.is_file():
        table = add_i1_i4(
            table,
            pd.read_parquet(cat_file, columns=["qid", "episode_start", "category"]),
            data_dir,
            targets,
        )
        internal = (*INTERNAL_COLS, "i1_lift", "i4")
    else:
        sys.stdout.write(f"категорий нет ({cat_file}) — I1 и I4 не считаются\n")
    ev_file = el.event_claims_path(data_dir)
    if ev_file.is_file():
        table = el.add_i3(
            table, pd.read_parquet(ev_file), cl.country_qids(links), claims[claims["prop"] == "P17"]
        )
        internal = (*internal, "i3_dated", "i3_event")
    else:
        sys.stdout.write(
            f"свойств событий нет ({ev_file}) — I3 не считается (python -m explain.event_link --fetch)\n"
        )
    table = add_i5(
        table, claims[claims["prop"] == "P31"], pd.Index(reg["qid"].unique()), data_dir, targets
    )
    path = sample_path(data_dir, args.theta)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    used = table[table["role"] != "feature"]
    sys.stdout.write(
        f"{path}: строк {len(table)} (подгонка и проверка {len(used)}), переходов {used['y'].sum()}; "
        f"i2_own {used['i2_own'].mean():.2%}, i2_neighbor {used['i2_neighbor'].mean():.2%}, "
        f"ext_contig {used['ext_contig'].mean():.2%}; i5 > 0 {(used['i5_share'] > 0).mean():.2%}\n"
    )
    comparisons = (
        ("I2 сверх базы (К13, внутренний)", I2_COLS, ()),
        (f"внутренние {'+'.join(internal)} сверх базы (К13)", internal, ()),
        ("внешние сверх базы (К13: коридор, соседство, язык)", EXT_COLS, ()),
        (f"внутренние {'+'.join(internal)} сверх базы и внешних (К13)", internal, EXT_COLS),
        (f"внешние сверх базы и внутренних {'+'.join(internal)} (К13)", EXT_COLS, internal),
    )
    for name, add, extra in comparisons:
        est = harness.get("info_gain").measure(gain_data(table, add, extra))
        sys.stdout.write(
            f"{name}: {est.value:.2e} бит/строку [{est.ci_low:.2e}; {est.ci_high:.2e}]\n"
        )
        if not args.no_journal:
            record(est, name, args.theta, len(used), int(used["y"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
