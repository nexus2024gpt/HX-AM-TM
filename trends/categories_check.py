"""Выборка для ручной проверки разметки категорий (концепция §12, этап 3: «ручная проверка выборки из 300»).

    python -m trends.categories_check            # θ = 90: derived/wikidata/categories_check.csv
    python -m trends.categories_check --score    # доля верных по заполненной колонке `verdict`

Выборка — 300 эпизодов с подтверждённым стартом, случайно (зерно 0), из разметки `trends.categories`. К каждому
— подпись и описание Wikidata (английские, иначе любые), категория, класс сущности и правило, по которому она
поставлена. Проверяющий пишет в колонку `verdict`: `ok` — категория верна, `wrong` — неверна (в `note` — какая
верна), `unclear` — не решить по подписи и описанию.

После правки правил по выборке ошибка оценивается на **свежей** выборке (`--seed 1`): та же выборка
после правки дала бы оценку, подогнанную под неё.

Оценка ошибки разметки — доля `wrong` среди `ok + wrong` с интервалом Уилсона 95 %; `unclear` — отдельно.

@invariant: выборка воспроизводима (зерно); вердикты пишет человек, код их только считает
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from trends import wikidata as wd
from world import scope

#: 300 — как велит концепция §12; при доле ошибок 10 % стандартная ошибка ≈ 1,7 п. п.
SAMPLE = 300
SEED = 0
Z95 = 1.959964


def check_path(data_dir: Path, seed: int = SEED) -> Path:
    """Файл выборки; у зерна, отличного от 0, — свой (свежая выборка после правки правил)."""
    name = "categories_check.csv" if seed == SEED else f"categories_check_seed{seed}.csv"
    return wd.wikidata_dir(data_dir) / name


def labels_query(qids: list[str]) -> str:
    values = " ".join(f"wd:{q}" for q in qids)
    return (
        "SELECT ?q ?label ?desc WHERE { VALUES ?q { " + values + " } "
        "OPTIONAL { ?q rdfs:label ?label . FILTER(LANG(?label) = 'en') } "
        "OPTIONAL { ?q schema:description ?desc . FILTER(LANG(?desc) = 'en') } }"
    )


def wilson(errors: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = errors / n
    den = 1 + Z95**2 / n
    mid = (p + Z95**2 / (2 * n)) / den
    half = Z95 * np.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / den
    return p, mid - half, mid + half


def score(table: pd.DataFrame) -> str:
    v = table["verdict"].fillna("").str.strip().str.lower()
    ok, wrong, unclear = (v == "ok").sum(), (v == "wrong").sum(), (v == "unclear").sum()
    p, lo, hi = wilson(int(wrong), int(ok + wrong))
    by_rule = (
        table.assign(v=v)[v.isin(["ok", "wrong"])]
        .groupby("rule")["v"]
        .apply(lambda s: (s == "wrong").mean())
    )
    return (
        f"проверено {ok + wrong + unclear} из {len(table)}: верно {ok}, неверно {wrong}, не решить {unclear}; "
        f"доля ошибок {p:.1%} [{lo:.1%}; {hi:.1%}]\nошибки по правилам:\n{by_rule.round(3).to_string()}\n"
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theta", type=int, default=90)
    ap.add_argument("--score", action="store_true")
    ap.add_argument(
        "--seed", type=int, default=SEED, help="другое зерно — свежая выборка после правки правил"
    )
    args = ap.parse_args(argv)
    settings = Settings.load()
    data_dir = settings.data_dir
    path = check_path(data_dir, args.seed)
    if args.score:
        sys.stdout.write(score(pd.read_csv(path, encoding="utf-8")))
        return 0
    if path.is_file():
        sys.stdout.write(f"{path} уже есть — не перезаписываю (там могут быть вердикты)\n")
        return 1
    labelled = pd.read_parquet(
        scope.world_dir(data_dir) / "trends" / f"categories_theta={args.theta}.parquet"
    )
    rng = np.random.default_rng(args.seed)
    sample = labelled.iloc[
        np.sort(rng.choice(len(labelled), size=min(SAMPLE, len(labelled)), replace=False))
    ]
    with wm.make_client(settings.user_agent) as client:
        resp = client.post(
            wd.ENDPOINT, data={"query": labels_query(sorted(set(sample["qid"]))), "format": "json"}
        )
        resp.raise_for_status()
    found = {
        b["q"]["value"].rsplit("/", 1)[-1]: (
            b.get("label", {}).get("value", ""),
            b.get("desc", {}).get("value", ""),
        )
        for b in resp.json()["results"]["bindings"]
    }
    out = sample[["qid", "episode_start", "category", "entity_class", "rule", "anchor"]].copy()
    out.insert(1, "label", out["qid"].map(lambda q: found.get(q, ("", ""))[0]))
    out.insert(2, "description", out["qid"].map(lambda q: found.get(q, ("", ""))[1]))
    out["verdict"], out["note"] = "", ""
    out.to_csv(path, index=False, encoding="utf-8")
    sys.stdout.write(f"{path}: {len(out)} строк к проверке\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
