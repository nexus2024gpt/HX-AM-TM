"""Замер утечки будущего в свойствах Wikidata: насколько свойства явления на дату старта отличаются от выгрузки «на сегодня».

    python -m trends.wikidata_asof               # выборка 300 эпизодов θ = 90, отчёт по свойствам

Концепция §5.2 (правило момента знания): значения, меняющиеся во времени (связи в Wikidata), берутся на дату
старта тренда, значение «на сегодня» — утечка будущего. Выгрузка `trends.wikidata` (`claims.parquet`) —
состояние на 10–11.12.2026. Этот модуль меряет, сколько она расходится с состоянием на дату старта: для
выборки эпизодов берётся правка элемента, действовавшая на день `t0` (MediaWiki API, `rvstart`), из неё —
те же свойства `PROPS` по тем же правилам ранга, что у `wdt:` в WDQS (предпочтительные, иначе обычные;
устаревшие — нет).

Итог по свойству: доля элементов выборки, где набор значений на t0 ≠ сегодняшнему, и из них — где сегодня
есть значения, которых на t0 не было (утечка), и где значения были, а сегодня их нет. Отдельно — доля
элементов, которых на t0 ещё не было (утечка целиком). Решение «выгрузка годится как вход прогноза или
нужна дата старта» принимается по этим числам — в протоколе, не здесь (TM-8).

Выход — `derived/wikidata/asof_sample.parquet` (QID, t0, свойство, значения на t0 и сегодня).

@invariant: только чтение (API и выгрузка); выборка — фиксированное зерно; данные после t0 в значения «на t0» не входят
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from trends import wikidata as wd
from trends.registry import registry_path

log = logging.getLogger(__name__)

API = "https://www.wikidata.org/w/api.php"
#: Выборка — 300 эпизодов: как ручная проверка разметки (концепция §12, этап 3); при доле расхождений 10 %
#: стандартная ошибка доли ≈ 1,7 п. п. — хватает, чтобы отличить «пренебрежимо» от «нужна дата старта».
SAMPLE = 300
SEED = 0
GAP_S = 0.5
RETRIES = 4


def asof_path(data_dir: Path) -> Path:
    return wd.wikidata_dir(data_dir) / "asof_sample.parquet"


def norm_time(value: str) -> str:
    """Время Wikidata → вид WDQS: без «+», точность года и месяца — первое число."""
    text = value.lstrip("+")
    date_part, _, rest = text.partition("T")
    y, m, d = [*date_part.split("-"), "00", "00"][:3]
    m, d = (m if m != "00" else "01"), (d if d != "00" else "01")
    return f"{y}-{m}-{d}T{rest or '00:00:00Z'}"


def best_values(statements: list[dict]) -> set[str]:
    """Значения свойства по правилам `wdt:`: предпочтительные, иначе обычные; устаревшие и пустые — нет."""
    live = [s for s in statements if s.get("rank") != "deprecated"]
    preferred = [s for s in live if s.get("rank") == "preferred"]
    out = set()
    for s in preferred or live:
        snak = s.get("mainsnak", {})
        if snak.get("snaktype") != "value":
            continue
        value = snak["datavalue"]["value"]
        if isinstance(value, dict) and "id" in value:
            out.add(value["id"])
        elif isinstance(value, dict) and "time" in value:
            out.add(norm_time(value["time"]))
    return out


def claims_at(client: httpx.Client, qid: str, day: pd.Timestamp) -> dict[str, set[str]] | None:
    """Свойства `PROPS` элемента по правке, действовавшей на конец дня `day`; None — элемента ещё не было."""
    params = {
        "action": "query", "prop": "revisions", "titles": qid, "rvlimit": 1, "rvdir": "older",
        "rvstart": f"{day:%Y-%m-%d}T23:59:59Z", "rvprop": "content|timestamp", "rvslots": "main",
        "format": "json", "formatversion": 2,
    }  # fmt: skip
    for attempt in range(RETRIES):
        try:
            resp = client.get(API, params=params)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(float(resp.headers.get("Retry-After", 0) or 0) or 5 * (attempt + 1))
                continue
            resp.raise_for_status()
            page = resp.json()["query"]["pages"][0]
            break
        except (httpx.TransportError, ValueError, KeyError):
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"{qid}: нет ответа API за {RETRIES} попыток")
    revisions = page.get("revisions")
    if not revisions:
        return None
    return parse_entity(json.loads(revisions[0]["slots"]["main"]["content"]))


def parse_entity(entity: dict) -> dict[str, set[str]] | None:
    """Свойства из JSON элемента; перенаправление (элемент слит с другим) — None, как «не было».

    Пустые утверждения Wikidata хранит как `[]`, а не `{}` (пустой массив PHP; замер 11.12.2026).
    """
    if "redirect" in entity:
        return None
    claims = entity.get("claims") or {}
    if not isinstance(claims, dict):
        claims = {}
    return {prop: best_values(claims.get(prop, [])) for prop in wd.PROPS}


def sample_episodes(data_dir: Path, asked: set[str], theta: int = 90) -> pd.DataFrame:
    episodes = pd.read_parquet(registry_path(data_dir, theta), columns=["qid", "t0"])
    episodes = episodes[episodes["t0"].notna() & episodes["qid"].isin(asked)]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(episodes), size=min(SAMPLE, len(episodes)), replace=False)
    return episodes.iloc[np.sort(pick)].reset_index(drop=True)


def compare(
    sample: pd.DataFrame, today: pd.DataFrame, past: dict[str, dict[str, set[str]] | None]
) -> pd.DataFrame:
    """Строка на (QID, свойство): значения на t0 и сегодня; `existed` — был ли элемент на t0."""
    now = today.groupby(["qid", "prop"])["value"].agg(set).to_dict()
    rows = []
    for qid, t0 in zip(sample["qid"], sample["t0"], strict=True):
        then = past[qid]
        for prop in wd.PROPS:
            rows.append({
                "qid": qid, "t0": t0, "prop": prop, "existed": then is not None,
                "at_t0": sorted(then.get(prop, set())) if then is not None else [],
                "today": sorted(now.get((qid, prop), set())),
            })  # fmt: skip
    return pd.DataFrame(rows)


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """По свойству: доля элементов с расхождением, с утечкой (сегодня есть новое), с потерей; только бывшие на t0."""
    t = table[table["existed"]].copy()
    t["added"] = [bool(set(b) - set(a)) for a, b in zip(t["at_t0"], t["today"], strict=True)]
    t["removed"] = [bool(set(a) - set(b)) for a, b in zip(t["at_t0"], t["today"], strict=True)]
    t["has_any"] = [bool(a) or bool(b) for a, b in zip(t["at_t0"], t["today"], strict=True)]
    t["changed"] = t["added"] | t["removed"]
    g = t.groupby("prop")
    return pd.DataFrame({
        "элементов_со_свойством": g["has_any"].sum(),
        "доля_расхождения": g["changed"].mean(),
        "доля_утечки": g["added"].mean(),
        "доля_потери": g["removed"].mean(),
    }).round(4)  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta", type=int, default=90)
    args = ap.parse_args(argv)
    settings = Settings.load()
    data_dir = settings.data_dir
    today = pd.read_parquet(wd.wikidata_dir(data_dir) / "claims.parquet")
    asked = set(pd.read_parquet(wd.wikidata_dir(data_dir) / "asked.parquet")["qid"])
    sample = sample_episodes(data_dir, asked, args.theta)
    past = {}
    with wm.make_client(settings.user_agent) as client:
        for n, (qid, t0) in enumerate(zip(sample["qid"], sample["t0"], strict=True), 1):
            past[qid] = claims_at(client, qid, pd.Timestamp(t0))
            time.sleep(GAP_S)
            if n % 50 == 0:
                log.info("элементов %d из %d", n, len(sample))
    table = compare(sample, today, past)
    wm.write_parquet_atomic(table, asof_path(data_dir))
    missing = 1 - table.drop_duplicates("qid")["existed"].mean()
    sys.stdout.write(
        f"{asof_path(data_dir)}: эпизодов {len(sample)}; элемента не было на t0: {missing:.1%}\n"
    )
    sys.stdout.write(summary(table).to_string() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
