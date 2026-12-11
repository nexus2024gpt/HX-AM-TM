"""Расстояние между странами — по столицам, для гравитационной базы (протокол 0006 §4; концепция §9.3, PPML).

    python -m countries.distance      # derived/countries/capitals.parquet (iso, столица, широта, долгота)

Столица — P36 элемента страны (`countries.links`), координаты — P625 столицы (WDQS). У страны с несколькими нынешними
столицами (без даты окончания у утверждения) берётся та, у которой больше население (P1082); при равенстве или без
населения — первая по QID (детерминированно). Расстояние — по большому кругу (гаверсинус), км.

**Дата знания.** Столицы за 2021–2026 стабильны; утверждение «на сегодня» здесь допустимо (не меняется в окнах
проверки), это записано в протоколе 0006.

@invariant: только чтение WDQS; страна без столицы или координат — нет строки (расстояние не придумывается)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from trends import wikidata as wd

EARTH_KM = 6371.0
QUERY = """SELECT ?iso ?cap ?coord ?pop WHERE {
  ?c wdt:P297 ?iso . FILTER NOT EXISTS { ?c wdt:P576 ?ended }
  ?c p:P36 ?st . ?st ps:P36 ?cap . FILTER NOT EXISTS { ?st pq:P582 ?stop }
  ?cap wdt:P625 ?coord .
  OPTIONAL { ?cap wdt:P1082 ?pop }
}"""


def capitals_path(data_dir: Path) -> Path:
    return data_dir / "derived" / "countries" / "capitals.parquet"


def parse(payload: dict) -> pd.DataFrame:
    rows = []
    for b in payload["results"]["bindings"]:
        lon, lat = b["coord"]["value"].removeprefix("Point(").removesuffix(")").split()
        pop = float(b["pop"]["value"]) if "pop" in b else np.nan
        rows.append(
            (b["iso"]["value"], b["cap"]["value"].rsplit("/", 1)[-1], float(lat), float(lon), pop)
        )
    table = pd.DataFrame(rows, columns=["iso", "capital", "lat", "lon", "pop"])
    table = table.sort_values(
        ["iso", "pop", "capital"], ascending=[True, False, True], na_position="last"
    )
    return table.drop_duplicates("iso").drop(columns="pop").reset_index(drop=True)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def distances(capitals: pd.DataFrame) -> dict[tuple[str, str], float]:
    c = capitals.set_index("iso")
    out = {}
    for a in c.index:
        d = haversine_km(c.at[a, "lat"], c.at[a, "lon"], c["lat"].to_numpy(), c["lon"].to_numpy())
        out.update({(a, b): float(x) for b, x in zip(c.index, d, strict=True) if b != a})
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = Settings.load()
    with wm.make_client(settings.user_agent) as client:
        resp = client.post(wd.ENDPOINT, data={"query": QUERY, "format": "json"})
        resp.raise_for_status()
    caps = parse(resp.json())
    path = capitals_path(settings.data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    wm.write_parquet_atomic(caps, path)
    d = distances(caps)
    sys.stdout.write(
        f"{path}: стран со столицей {len(caps)}; DE–AT {d.get(('DE', 'AT'), float('nan')):.0f} км, "
        f"US–GB {d.get(('US', 'GB'), float('nan')):.0f} км, AU–NZ {d.get(('AU', 'NZ'), float('nan')):.0f} км\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
