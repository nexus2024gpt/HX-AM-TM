"""Повестка страны перед стартом тренда: доля внимания к явлениям того же ключа — основа I1 и I5 (концепция §6.1; К13).

Для строки (явление, страна-цель B, t0) и ключа явления k (класс P31 — для I5, категория — для I1):

    share = просмотры B за дни [t0 − WINDOW, t0 − 1] на явлениях с ключом k / все просмотры B за эти дни
    avg   = среднее share по всем странам охвата за те же дни (страна без просмотров ключа — 0)

Дни строго до t0 — известны в момент прогноза (концепция §5.2). Само явление в повестку входит, если его
уже смотрели в B до t0 (это тоже знание к t0).

**I5 — смысловая близость к повестке:** `share` по классу P31. У явления несколько классов; берётся самый
редкий среди классов, встречающихся хотя бы у `MIN_CLASS_ITEMS` явлений реестра: редкий класс точнее говорит,
«о чём» явление («футбольный клуб», а не «организация»), а класс из одного-двух явлений повестки не образует.
**I1 — тема в повестке:** `share − avg` по категории — лифт относительно средней повестки стран (без
сглаживающих констант).

Вход — панель среды «мир» (`derived/world/panel`, страна × явление × день), по месяцам: целиком она
не помещается в память (377 млн строк, замер 11.12.2026). Держатся только ключи явлений выборки.

@invariant: дни с t0 и позже в повестку строки не входят
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from world import scope

#: Окно повестки — 7 дней: неделя снимает недельный цикл и короче горизонта перехода (14 дней).
WINDOW = 7
#: Класс должен быть у ≥ 20 явлений реестра, чтобы образовать повестку (иначе share почти всегда 0).
MIN_CLASS_ITEMS = 20


def rarest_class(p31: pd.DataFrame, universe: pd.Index) -> pd.Series:
    """QID → самый редкий класс P31 среди классов, встречающихся у ≥ `MIN_CLASS_ITEMS` явлений `universe`."""
    links = p31[p31["qid"].isin(universe)][["qid", "value"]].drop_duplicates()
    size = links["value"].value_counts()
    links = links[links["value"].map(size) >= MIN_CLASS_ITEMS]
    links = links.assign(size=links["value"].map(size)).sort_values(["qid", "size", "value"])
    return links.drop_duplicates("qid").set_index("qid")["value"]


def panel_months(data_dir: Path) -> list[Path]:
    return sorted((scope.world_dir(data_dir) / "panel").glob("month=*.parquet"))


def daily_key_views(
    months: list[Path], key_of: pd.Series, keys: set[str], countries: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(страна, день, ключ) → просмотры только по нужным ключам; (страна, день) → все просмотры."""
    parts, totals = [], []
    for path in months:
        panel = pd.read_parquet(path, columns=["day", "country_code", "qid", "views"])
        panel = panel[panel["country_code"].isin(countries)]
        totals.append(panel.groupby(["country_code", "day"], as_index=False)["views"].sum())
        panel = panel.assign(key=panel["qid"].map(key_of))
        panel = panel[panel["key"].isin(keys)]
        parts.append(panel.groupby(["country_code", "day", "key"], as_index=False)["views"].sum())
    return pd.concat(parts, ignore_index=True), pd.concat(totals, ignore_index=True)


def agenda(
    rows: pd.DataFrame,
    key_col: str,
    key_views: pd.DataFrame,
    totals: pd.DataFrame,
    n_countries: int,
) -> pd.DataFrame:
    """Для строк (`target`, `t0`, ключ в `key_col`) — `share` и `avg` за окно до t0.

    Обе — среднее дневных долей за `WINDOW` дней (день без просмотров ключа — 0), поэтому `share − avg`
    сравнивает одно с одним.
    """
    kv = key_views.merge(totals, on=["country_code", "day"], suffixes=("", "_tot"))
    kv["day_share"] = kv["views"] / kv["views_tot"]
    by_country = kv.set_index(["country_code", "day", "key"])["day_share"]
    by_day = kv.groupby(["day", "key"])["day_share"].sum() / n_countries
    req = rows[["target", "t0", key_col]].drop_duplicates().dropna()
    req = req.rename(columns={"target": "country_code", key_col: "key"}).reset_index(drop=True)
    days = req.loc[req.index.repeat(WINDOW)].reset_index(drop=True)
    offsets = np.tile(np.arange(1, WINDOW + 1), len(req))
    days["day"] = pd.to_datetime(days["t0"]) - pd.to_timedelta(offsets, unit="D")
    days = days.join(by_country.rename("own"), on=["country_code", "day", "key"])
    days = days.join(by_day.rename("all"), on=["day", "key"])
    g = days.groupby(["country_code", "t0", "key"])
    out = pd.DataFrame({
        "share": g["own"].sum() / WINDOW,
        "avg": g["all"].sum() / WINDOW,
    }).reset_index()  # fmt: skip
    return out.rename(columns={"country_code": "target", "key": key_col})


def predisposition(key_views: pd.DataFrame, totals: pd.DataFrame, n_countries: int) -> pd.DataFrame:
    """I4: средняя дневная доля ключа у страны за период минус средняя по странам; (страна, ключ) → `i4`.

    Вход — `daily_key_views` только за период частот (концепция §6.1: «оценивается только на обучении»).
    """
    kv = key_views.merge(totals, on=["country_code", "day"], suffixes=("", "_tot"))
    kv["day_share"] = kv["views"] / kv["views_tot"]
    n_days = totals.groupby("country_code")["day"].nunique()
    wide = kv.groupby(["country_code", "key"])["day_share"].sum().unstack(fill_value=0.0)
    wide = wide.reindex(
        n_days.index, fill_value=0.0
    )  # страна без просмотров ключа — доля 0, не пропуск
    wide = wide.div(n_days, axis=0)
    i4 = wide - wide.sum(axis=0) / n_countries
    return i4.stack().rename("i4").reset_index().rename(columns={"level_0": "country_code"})
