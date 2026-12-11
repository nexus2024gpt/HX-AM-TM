"""Тождество строк Google Trending Now: строка запроса → QID по словарю названий статей (этап 1; TM-3).

    python -m identity.trend_strings      # derived/titles/gta_qid.parquet и доля сопоставленных

Строка тренда — поисковый запрос («real madrid», «patrick mahomes»), а не ключ. Первая ступень каскада
тождества (PIPELINE, шаг 9) — **без модели**: сама строка сверяется с
нормализованными названиями статей, для которых QID уже известен (`identity.titles`, источники B и C).
Нормализация: нижний регистр, `_` → пробел; вторая попытка — без уточнения в скобках («Gladiator (2000 film)»
→ «gladiator»). Принимается только **однозначное** совпадение: если название в разных разделах ведёт к разным
QID — строка остаётся без тождества (`ambiguous`), а не угадывается. Несопоставленное — состояние, не ноль
(TM-5); следующая ступень (единый вход DeepSeek) — после решения о расходе (ADR-0009 §10).

**Варианты из `trend_breakdown` не используются** (замер 10.12.2026, выборка 40): это соседние запросы, а не
сам тренд — «raiders vs chiefs» уходил в регбийный клуб Chiefs, «bomb cyclone» — в фильм; главное явление
угадано примерно в 5 из 25. Точность правила «сама строка» — `PRECISION_NOTE`.

**Служебные страницы не принимаются** (замер 10.12.2026: страница неоднозначности — главный источник ошибок): у
совпавших QID дотягивается P31 (только у них, кэш `gta_p31.parquet`), и совпадение со страницей неоднозначности,
категорией или списком Википедии получает правило `service` без тождества.

Словарь растёт со сборами B и C: прогон повторяется, таблица пересобирается целиком.

@invariant: модель не вызывается; неоднозначное совпадение не принимается
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings, read_env
from trends import wikidata as wd

#: Точность по ручной проверке выборки (обновляется вместе с замером).
PRECISION_NOTE = (
    "выборка 60 (10.12.2026): верно 53, спорно 2 (общее понятие вместо события), ошибочно 5 "
    "(страница неоднозначности, одноимённое произведение, чужой национальный праздник)"
)
PAREN = re.compile(r"\s*\([^)]*\)\s*$")


def normalize(text: str) -> str:
    return " ".join(str(text).replace("_", " ").lower().split())


def dictionary(qid_map: pd.DataFrame) -> tuple[dict[str, str], set[str]]:
    """(нормализованное название → QID, неоднозначные названия) — точные названия и названия без скобок.

    Точное название сильнее урезанного: урезанное добавляется, только если такого точного нет.
    """
    known = qid_map.dropna(subset=["qid"])
    exact = pd.DataFrame({"key": known["article"].map(normalize), "qid": known["qid"]})
    stripped = pd.DataFrame({"key": known["article"].map(lambda a: normalize(PAREN.sub("", str(a)))),
                             "qid": known["qid"]})  # fmt: skip
    stripped = stripped[~stripped["key"].isin(set(exact["key"]))]
    out: dict[str, str] = {}
    ambiguous: set[str] = set()
    for table in (exact, stripped):
        groups = table.drop_duplicates().groupby("key")["qid"]
        n = groups.nunique()
        ambiguous |= set(n[n > 1].index)
        for key, qid in groups.first()[n == 1].items():
            out.setdefault(key, qid)
    return out, ambiguous


def match(trends: pd.DataFrame, lookup: dict[str, str], ambiguous: set[str]) -> pd.DataFrame:
    """По уникальным строкам: qid (только сама строка), правило, неоднозначность."""
    keys = trends["trends"].map(normalize)
    qid = keys.map(lookup)
    return pd.DataFrame(
        {
            "trends": trends["trends"].to_numpy(),
            "qid": qid.to_numpy(),
            "rule": qid.notna().map({True: "trend", False: "none"}).to_numpy(),
            "ambiguous": (qid.isna() & keys.isin(ambiguous)).to_numpy(),
        }
    )


#: Служебные классы Википедии: неоднозначность, категория, список (как служебные в `trends.categories`).
SERVICE_CLASSES = frozenset({"Q4167410", "Q4167836", "Q13406463"})


def p31_of(data_dir: Path, qids: list[str]) -> pd.DataFrame:
    """P31 для QID (кэш `derived/titles/gta_p31.parquet`; спрошенные без P31 — строка с пустым значением)."""
    path = data_dir / "derived" / "titles" / "gta_p31.parquet"
    cached = pd.read_parquet(path) if path.is_file() else pd.DataFrame(columns=["qid", "value"])
    todo = sorted(set(qids) - set(cached["qid"]))
    frames = [cached]
    with wm.make_client(Settings.load().user_agent) as client:
        for start in range(0, len(todo), wd.BATCH):
            part = todo[start : start + wd.BATCH]
            got = wd.fetch(client, part, ("P31",))[["qid", "value"]]
            frames += [
                got,
                pd.DataFrame({"qid": sorted(set(part) - set(got["qid"])), "value": None}),
            ]
    table = pd.concat(frames, ignore_index=True).drop_duplicates()
    wm.write_parquet_atomic(table, path)
    return table


def drop_service(table: pd.DataFrame, p31: pd.DataFrame) -> pd.DataFrame:
    """Совпадение со служебной страницей — без тождества, правило `service`."""
    service = set(p31.loc[p31["value"].isin(SERVICE_CLASSES), "qid"])
    hit = table["qid"].isin(service)
    out = table.copy()
    out.loc[hit, "rule"] = "service"
    out.loc[hit, "qid"] = None
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Path(read_env().get("TM_DATA_DIR", ""))
    lookup, ambiguous = dictionary(
        pd.read_parquet(data_dir / "derived" / "titles" / "qid_map.parquet")
    )
    gta = pd.read_parquet(
        data_dir / "snapshots" / "google_trend_archive" / "trends.parquet",
        columns=["trends"],
    )
    uniq = gta.drop_duplicates("trends")
    table = match(uniq, lookup, ambiguous)
    table = drop_service(table, p31_of(data_dir, sorted(set(table["qid"].dropna()))))
    out = data_dir / "derived" / "titles" / "gta_qid.parquet"
    wm.write_parquet_atomic(table, out)
    rows_matched = (
        gta["trends"].map(dict(zip(table["trends"], table["qid"].notna(), strict=True))).mean()
    )
    sys.stdout.write(
        f"{out}: словарь {len(lookup)} названий; строк {len(table)}; сопоставлено {table['qid'].notna().mean():.1%} "
        f"строк и {rows_matched:.1%} записей архива; неоднозначных без тождества {table['ambiguous'].mean():.1%}\n"
        f"{table['rule'].value_counts(normalize=True).round(3).to_dict()}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
