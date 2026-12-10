"""Срезы слоя «доступ (мембрана)»: отключения интернета (IODA) и блокировки Википедии (OONI) — этап 1.

    python -m collect.membrane           # все страны источника A, окно 06.02.2023 – 31.12.2025

Для естественных экспериментов (ADR-0007 П2) и критериев O1, A5, A6 реестра стран:
  - **IODA** (`api.ioda.inetintel.cc.gatech.edu/v2/outages/events`) — события отключений по стране: начало,
    длительность, источник сигнала, оценка. Пишется `snapshots/membrane/ioda_outages.parquet`;
  - **OONI** (`api.ooni.io/api/v1/aggregation`) — измерения доступности `www.wikipedia.org` и `en.wikipedia.org`
    по стране и дню: всего, норма, аномалия, подтверждённая блокировка, сбой. Пишется
    `snapshots/membrane/ooni_wikipedia.parquet`.

Доступ без ключа проверен обращением 10.12.2026. Страна без измерений — отсутствие строк, а не «не
блокировалась» (TM-5): у OONI измеряют добровольцы, и дней без измерений много. Срез несёт время выгрузки.
Данные не правятся: что вернул API, то и записано.

@invariant: окно не выходит за 31.12.2025; запись parquet атомарна
"""

from __future__ import annotations

import logging
import ssl
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd

from collect import wikimedia as wm
from collect.config import read_env
from countries.visibility import WINDOW_FIRST, WINDOW_LAST

log = logging.getLogger("collect.membrane")
IODA_URL = "https://api.ioda.inetintel.cc.gatech.edu/v2/outages/events"
OONI_URL = "https://api.ooni.io/api/v1/aggregation"
OONI_DOMAINS = ("www.wikipedia.org", "en.wikipedia.org")
IODA_LIMIT = 10_000
#: Пауза между запросами: обе службы некоммерческие, нагрузку не создаём.
GAP_S = 0.5
RETRIES = 3


def membrane_dir(data_dir: Path) -> Path:
    return data_dir / "snapshots" / "membrane"


def _epoch(day: date, end: bool = False) -> int:
    moment = (
        datetime(day.year, day.month, day.day, 23, 59, 59)
        if end
        else datetime(day.year, day.month, day.day)
    )
    return int(moment.replace(tzinfo=UTC).timestamp())


def parse_ioda(payload: dict, country: str) -> pd.DataFrame:
    rows = payload.get("data") or []
    frame = pd.DataFrame(rows, columns=["start", "duration", "datasource", "method", "score"])
    frame.insert(0, "country_code", country)
    frame["start"] = pd.to_datetime(frame["start"], unit="s", utc=True)
    return frame


def parse_ooni(payload: dict, country: str, domain: str) -> pd.DataFrame:
    rows = payload.get("result") or []
    columns = ["measurement_start_day", "measurement_count", "ok_count", "anomaly_count",
               "confirmed_count", "failure_count"]  # fmt: skip
    frame = pd.DataFrame(rows, columns=columns).rename(columns={"measurement_start_day": "day"})
    frame.insert(0, "domain", domain)
    frame.insert(0, "country_code", country)
    frame["day"] = pd.to_datetime(frame["day"])
    return frame


def _get(client: httpx.Client, url: str, params: dict) -> dict:
    for attempt in range(RETRIES + 1):
        try:
            resp = client.get(url, params=params)
            if resp.status_code == 429 and attempt < RETRIES:
                time.sleep(10 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            if attempt == RETRIES:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("недостижимо")


def fetch_ioda(client: httpx.Client, country: str) -> pd.DataFrame:
    params = {"from": _epoch(WINDOW_FIRST), "until": _epoch(WINDOW_LAST, end=True), "entityType": "country",
              "entityCode": country, "limit": IODA_LIMIT}  # fmt: skip
    frame = parse_ioda(_get(client, IODA_URL, params), country)
    if len(frame) >= IODA_LIMIT:
        raise RuntimeError(
            f"IODA {country}: {len(frame)} событий — упёрлись в предел выдачи, нужна разбивка"
        )
    return frame


def fetch_ooni(client: httpx.Client, country: str, domain: str) -> pd.DataFrame:
    params = {"probe_cc": country, "since": WINDOW_FIRST.isoformat(), "until": WINDOW_LAST.isoformat(),
              "domain": domain, "axis_x": "measurement_start_day"}  # fmt: skip
    return parse_ooni(_get(client, OONI_URL, params), country, domain)


def countries(data_dir: Path) -> list[str]:
    from countries.visibility import output_path

    codes = pd.read_parquet(output_path(data_dir), columns=["country_code"])[
        "country_code"
    ].unique()
    return sorted(c for c in codes if len(c) == 2 and c.isalpha())


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    out = membrane_dir(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    fetched = datetime.now(UTC).isoformat(timespec="seconds")
    ioda, ooni, failed = [], [], []
    headers = {"User-Agent": "research-client/1.0"}
    with httpx.Client(verify=ssl.create_default_context(), timeout=120, headers=headers) as client:
        for n, cc in enumerate(countries(data_dir), 1):
            try:
                ioda.append(fetch_ioda(client, cc))
                time.sleep(GAP_S)
                for domain in OONI_DOMAINS:
                    ooni.append(fetch_ooni(client, cc, domain))
                    time.sleep(GAP_S)
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                failed.append(f"{cc}: {exc.__class__.__name__}")
            if n % 20 == 0:
                log.info("стран %d", n)
    for name, frames in (("ioda_outages", ioda), ("ooni_wikipedia", ooni)):
        table = pd.concat(frames, ignore_index=True)
        table["fetched_at"] = fetched
        wm.write_parquet_atomic(table, out / f"{name}.parquet")
        sys.stdout.write(f"{name}: строк {len(table)}, стран {table['country_code'].nunique()}\n")
    sys.stdout.write(f"без ответа: {failed or 'нет'}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
