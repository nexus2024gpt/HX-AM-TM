"""I3 «совпадение с событием»: явление датировано около t0 и связано со страной-целью (концепция §6.1; К13).

    python -m explain.event_link --fetch        # свойства дат и места для явлений выборки → derived/wikidata/event_claims.parquet

Концепция §6.1, I3: тренд связан с текущим или ожидаемым событием в стране (граф Wikidata). Здесь — ближний
круг графа, сама сущность явления:
  - `i3_dated` — у явления есть момент (P585), начало (P580) или конец (P582) в пределах ±`DATE_WINDOW` дней
    от t0. Будущая дата допустима: ожидаемое событие (турнир, выборы, премьера) известно заранее;
  - `i3_event` — `i3_dated` и явление связано с B: страна (P17) = B или место (P276), страна которого (P17) = B.
Дальний круг (событие — другая сущность, связанная с явлением) — следующий шаг, не здесь.

**Дата знания** — та же оговорка, что у I2 (концепция §5.2, BACKLOG): свойства — «на сегодня»; у события,
которое случилось внезапно, дата могла появиться в Wikidata после t0.

Свойства берутся только для явлений выборки `explain.world_sample` (WDQS, `trends.wikidata.fetch`), кэш
дополняется: спрошенные QID повторно не спрашиваются.

@invariant: признак не читает исход; дата сравнивается только с t0 строки
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from trends import wikidata as wd

log = logging.getLogger(__name__)

EVENT_PROPS = ("P585", "P580", "P582", "P276")
DATE_PROPS = ("P585", "P580", "P582")
#: ±14 дней — горизонт перехода: событие, до которого больше двух недель, ещё не «текущее или ожидаемое»
#: в окне, где меряется исход.
DATE_WINDOW = 14
YEAR_MIN, YEAR_MAX = 2020, 2030


def event_claims_path(data_dir: Path) -> Path:
    return wd.wikidata_dir(data_dir) / "event_claims.parquet"


def fetch_events(data_dir: Path, qids: list[str]) -> pd.DataFrame:
    """Свойства `EVENT_PROPS` и страна (P17) мест P276; докачка в кэш."""
    path = event_claims_path(data_dir)
    cached = (
        pd.read_parquet(path) if path.is_file() else pd.DataFrame(columns=["qid", "prop", "value"])
    )
    asked = set(cached.loc[cached["prop"] == "_asked", "qid"])
    todo = sorted(set(qids) - asked)
    settings = Settings.load()
    frames = [cached]
    with wm.make_client(settings.user_agent) as client:
        for n, start in enumerate(range(0, len(todo), wd.BATCH), 1):
            part = todo[start : start + wd.BATCH]
            frames += [
                wd.fetch(client, part, EVENT_PROPS),
                pd.DataFrame({"qid": part, "prop": "_asked", "value": ""}),
            ]
            time.sleep(wd.GAP_S)
            if n % 10 == 0:
                log.info("явлений %d из %d", min(start + wd.BATCH, len(todo)), len(todo))
                wm.write_parquet_atomic(pd.concat(frames, ignore_index=True), path)
        table = pd.concat(frames, ignore_index=True)
        places = sorted(
            set(table.loc[table["prop"] == "P276", "value"])
            - set(table.loc[table["prop"] == "_place_asked", "qid"])
        )
        for start in range(0, len(places), wd.BATCH):
            part = places[start : start + wd.BATCH]
            got = wd.fetch(client, part, ("P17",)).assign(prop="_place_P17")
            frames += [got, pd.DataFrame({"qid": part, "prop": "_place_asked", "value": ""})]
            time.sleep(wd.GAP_S)
    table = pd.concat(frames, ignore_index=True).drop_duplicates()
    wm.write_parquet_atomic(table, path)
    return table


def add_i3(
    table: pd.DataFrame, events: pd.DataFrame, country_qids: dict[str, str], p17: pd.DataFrame
) -> pd.DataFrame:
    """`i3_dated`, `i3_event` для строк (`qid`, `t0`, `target`). `p17` — (qid, value) страны явлений."""
    dates = events[events["prop"].isin(DATE_PROPS)].copy()
    # Даты вне 2020–2030 до t0 ± 14 дней (t0 — 2023–2025) не дотягиваются, а pandas их не вмещает
    # (11.12.2026: дата 1562 года — переполнение наносекундного типа); отбрасываются до разбора.
    year = pd.to_numeric(dates["value"].str.lstrip("+").str[:4], errors="coerce")
    dates = dates[(year >= YEAR_MIN) & (year <= YEAR_MAX)]
    dates["date"] = pd.to_datetime(dates["value"], errors="coerce", utc=True).dt.tz_localize(None)
    dates = dates.dropna(subset=["date"])[["qid", "date"]]
    rows = table[["qid", "t0"]].reset_index().merge(dates, on="qid")
    near = (rows["date"] - pd.to_datetime(rows["t0"])).abs() <= pd.Timedelta(days=DATE_WINDOW)
    dated_idx = set(rows.loc[near, "index"])
    iso_of = {q: iso for iso, q in country_qids.items()}
    # У места бывает несколько стран (11.12.2026: дубли в индексе ломали сопоставление) — соединение, а не индекс.
    place_country = events.loc[events["prop"] == "_place_P17", ["qid", "value"]]
    place_country = place_country.assign(iso=place_country["value"].map(iso_of))[["qid", "iso"]]
    places = events.loc[events["prop"] == "P276", ["qid", "value"]].merge(
        place_country.rename(columns={"qid": "value"}), on="value"
    )
    own = p17.assign(iso=p17["value"].map(iso_of))[["qid", "iso"]]
    linked = pd.concat([own, places[["qid", "iso"]]]).dropna().groupby("qid")["iso"].agg(set)
    out = table.copy()
    out["i3_dated"] = out.index.isin(dated_idx).astype(int)
    link = [
        isinstance(s, set) and b in s
        for s, b in zip(out["qid"].map(linked), out["target"], strict=True)
    ]
    out["i3_event"] = out["i3_dated"] * pd.Series(link, index=out.index).astype(int)
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta", type=int, default=90)
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args(argv)
    from explain import world_sample as ws

    data_dir = Settings.load().data_dir
    sample = pd.read_parquet(ws.sample_path(data_dir, args.theta), columns=["qid"])
    if args.fetch:
        table = fetch_events(data_dir, sorted(sample["qid"].unique()))
        n_dated = table.loc[table["prop"].isin(DATE_PROPS), "qid"].nunique()
        sys.stdout.write(
            f"{event_claims_path(data_dir)}: явлений с датой {n_dated} из {sample['qid'].nunique()}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
