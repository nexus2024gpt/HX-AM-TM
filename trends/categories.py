"""Разметка эпизодов: категория (15, ADR-0004 §4) и класс сущности по свойствам Wikidata (концепция §5.3; этап 3).

    python -m trends.categories            # θ = 90: предки классов (докачка) и разметка подтверждённых эпизодов

**Как.** Класс явления (P31) поднимается по «подклассу» (P279*) до опорных классов `ANCHORS`; категория —
первый опорный класс по порядку списка (частное раньше общего: видеоигра раньше программы, катастрофа
раньше события). Подписи опорных классов сверены с Wikidata 10.12.2026, добавленных — 11.12.2026 (TM-12).
Предки классов — обход прямых родителей P279 по уровням с кэшем (`class_parents.parquet`) и замыкание у себя
(`class_anchors.parquet`); тяжёлые P279* в WDQS обрывались (11.12.2026).

**Явление без P31** — само класс («кинематографический приём», «отбеливание»): размечается по своим
предкам P279, правило `P279` (11.12.2026: таких — половина неразмеченных эпизодов θ90).

Правила вне классов:
  - **смерть** — персона (Q5) с датой смерти (P570) в 7 днях до старта эпизода или в день старта: известно к t0;
  - **место** — класс места; категории для мест в каноне нет. Допущение, записанное заранее: статья о месте
    становится новым явлением из-за события в нём → «новости и события в мире». Метка правила `place`
    позволяет проверить допущение выборкой;
  - **служебная страница** Википедии (категория, неоднозначность, список) — не тренд, в долю размеченных не
    входит и считается отдельно.

Доля размеченных считается по подтверждённым эпизодам без служебных; цель этапа — ≥ 94 % (решение
владельца 11.12.2026; было 95 %: остаток — элементы Wikidata без классов). Ручная проверка
выборки — отдельным шагом.

@invariant: категория выводится только из свойств Wikidata (выгрузка «на сегодня» — утечка измерена,
`trends.wikidata_asof`) и даты старта
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

from collect import wikimedia as wm
from collect.config import Settings
from trends import wikidata as wd
from trends.registry import registry_path
from world import scope

log = logging.getLogger("trends.categories")

NEWS = "новости и события в мире"
DISASTER = "катастрофы, войны, кризисы"
DEATHS = "смерти и юбилеи известных людей"
POLITICS = "политика"
SPORT = "спорт"
SCREEN = "кино и сериалы"
MUSIC = "музыка"
PERSONS = "персоны и знаменитости"
TECH = "технологии, продукты, бренды"
GAMES = "игры"
MEMES = "мемы, челленджи, интернет-культура"
SCIENCE = "наука и здоровье"
RELIGION = "религия и праздники"
LIFESTYLE = "еда, мода, лайфстайл"
HISTORY = "история и культура (статьи-«долгожители»)"
CATEGORIES = (NEWS, DISASTER, DEATHS, POLITICS, SPORT, SCREEN, MUSIC, PERSONS, TECH, GAMES, MEMES, SCIENCE,
              RELIGION, LIFESTYLE, HISTORY)  # fmt: skip
SERVICE = "служебная"
PLACE = "место"

#: (опорный класс, подпись в Wikidata, категория, класс сущности) — порядок = приоритет.
ANCHORS: tuple[tuple[str, str, str, str], ...] = (
    ("Q4167836", "Wikimedia category", SERVICE, SERVICE),
    ("Q4167410", "Wikimedia disambiguation page", SERVICE, SERVICE),
    ("Q13406463", "Wikimedia list article", SERVICE, SERVICE),
    ("Q3839081", "disaster", DISASTER, "событие"),
    ("Q8065", "natural disaster", DISASTER, "событие"),
    ("Q198", "war", DISASTER, "событие"),
    ("Q350604", "armed conflict", DISASTER, "событие"),
    ("Q178561", "battle", DISASTER, "событие"),
    ("Q171558", "accident", DISASTER, "событие"),
    ("Q2223653", "terrorist attack", DISASTER, "событие"),
    ("Q44512", "epidemic", DISASTER, "событие"),
    ("Q40231", "public election", POLITICS, "событие"),
    ("Q43109", "referendum", POLITICS, "событие"),
    ("Q273120", "protest", POLITICS, "событие"),
    ("Q7278", "political party", POLITICS, "организация"),
    ("Q49773", "social movement", POLITICS, "организация"),
    # Третий круг 11.12.2026 по ручной проверке 300 (ошибка 11,5 %): класс — перед тем, что его перехватывал.
    ("Q486972", "human settlement", PLACE, "место"),  # города уходили в «правительство»
    ("Q7188", "government", POLITICS, "организация"),
    ("Q820655", "statute", POLITICS, "понятие"),
    ("Q13406554", "sports competition", SPORT, "событие"),
    ("Q27020041", "sports season", SPORT, "событие"),
    ("Q16510064", "sporting event", SPORT, "событие"),
    ("Q12973014", "sports team", SPORT, "организация"),
    ("Q476028", "association football club", SPORT, "организация"),
    ("Q847017", "sports club", SPORT, "организация"),
    ("Q349", "sport", SPORT, "понятие"),
    ("Q7889", "video game", GAMES, "произведение"),
    ("Q7058673", "video game series", GAMES, "произведение"),
    ("Q11424", "film", SCREEN, "произведение"),
    ("Q5398426", "television series", SCREEN, "произведение"),
    ("Q15416", "television program", SCREEN, "произведение"),
    ("Q21191270", "television series episode", SCREEN, "произведение"),
    ("Q3464665", "television series season", SCREEN, "произведение"),
    ("Q581714", "animated series", SCREEN, "произведение"),
    ("Q24856", "film series", SCREEN, "произведение"),
    ("Q1983062", "episode", SCREEN, "произведение"),
    ("Q2431196", "audiovisual work", SCREEN, "произведение"),
    ("Q105543609", "musical work/composition", MUSIC, "произведение"),
    ("Q482994", "album", MUSIC, "произведение"),
    ("Q134556", "single", MUSIC, "произведение"),
    ("Q7366", "song", MUSIC, "произведение"),
    ("Q215380", "musical group", MUSIC, "организация"),
    ("Q2088357", "musical ensemble", MUSIC, "организация"),
    ("Q868557", "music festival", MUSIC, "событие"),
    ("Q1573906", "concert tour", MUSIC, "событие"),
    ("Q2927074", "internet meme", MEMES, "понятие"),
    ("Q12136", "disease", SCIENCE, "понятие"),
    ("Q12140", "medication", SCIENCE, "продукт"),
    ("Q11173", "chemical compound", SCIENCE, "понятие"),
    ("Q16521", "taxon", SCIENCE, "понятие"),
    ("Q6999", "astronomical object", SCIENCE, "понятие"),
    ("Q40218", "spacecraft", SCIENCE, "продукт"),
    ("Q2133344", "space mission", SCIENCE, "событие"),
    ("Q7397", "software", TECH, "продукт"),
    ("Q35127", "website", TECH, "продукт"),
    ("Q17517", "mobile phone", TECH, "продукт"),
    ("Q3231690", "car model", TECH, "продукт"),
    ("Q431289", "brand", TECH, "продукт"),
    ("Q2095", "food", LIFESTYLE, "продукт"),  # выпечка уходила в «продукт»
    ("Q1618899", "fashion label", LIFESTYLE, "бренд"),
    ("Q2424752", "product", TECH, "продукт"),
    ("Q2385804", "educational institution", SCIENCE, "организация"),  # вузы и школы — в «компанию»
    ("Q783794", "company", TECH, "организация"),
    ("Q4830453", "business", TECH, "организация"),
    ("Q1445650", "holiday", RELIGION, "событие"),
    ("Q2558684", "world day", RELIGION, "событие"),
    ("Q9174", "religion", RELIGION, "понятие"),
    ("Q178885", "deity", RELIGION, "понятие"),
    ("Q43115", "saint", RELIGION, "персона"),
    ("Q746549", "dish", LIFESTYLE, "продукт"),
    ("Q40050", "drink", LIFESTYLE, "продукт"),
    ("Q11460", "clothing", LIFESTYLE, "продукт"),
    ("Q3024240", "historical country", HISTORY, "место"),
    ("Q839954", "archaeological site", HISTORY, "место"),
    ("Q7725634", "literary work", HISTORY, "произведение"),
    ("Q2334719", "legal case", POLITICS, "событие"),  # суды — в «письменное произведение»
    ("Q47461344", "written work", HISTORY, "произведение"),
    ("Q3305213", "painting", HISTORY, "произведение"),
    ("Q838948", "work of art", HISTORY, "произведение"),
    ("Q95074", "fictional character", HISTORY, "персона"),
    ("Q15632617", "fictional human", HISTORY, "персона"),
    ("Q196600", "media franchise", HISTORY, "произведение"),
    ("Q7725310", "series of creative works", HISTORY, "произведение"),
    ("Q17537576", "creative work", HISTORY, "произведение"),
    # Добавлены 11.12.2026 по частым классам неразмеченных эпизодов (θ90: размечено 88,1 %); подписи сверены
    # запросом к WDQS в тот же день. Ступень разметки, не проверки: итог оценивает ручная выборка 300.
    ("Q4164871", "position", POLITICS, "должность"),
    ("Q294414", "public office", POLITICS, "должность"),
    ("Q19571328", "electoral result", POLITICS, "событие"),
    ("Q112193867", "type of disease", SCIENCE, "понятие"),
    ("Q113145171", "type of chemical entity", SCIENCE, "понятие"),
    ("Q188451", "music genre", MUSIC, "понятие"),
    ("Q811704", "rolling stock class", TECH, "продукт"),
    ("Q19832486", "locomotive class", TECH, "продукт"),
    ("Q15056995", "aircraft model", TECH, "продукт"),
    ("Q559026", "ship class", TECH, "продукт"),
    ("Q15142894", "weapon model", TECH, "продукт"),
    ("Q100710213", "combat vehicle model", TECH, "продукт"),
    ("Q18487055", "missile model", TECH, "продукт"),
    ("Q618779", "award", HISTORY, "понятие"),
    ("Q38033430", "class of award", HISTORY, "понятие"),
    ("Q107357104", "type of dance", HISTORY, "понятие"),
    ("Q3331189", "version, edition or translation", HISTORY, "произведение"),
    ("Q17524420", "aspect of history", HISTORY, "понятие"),
    ("Q74817647", "aspect in a geographic region", HISTORY, "понятие"),
    ("Q26401003", "individual animal", PERSONS, "животное"),
    ("Q726", "horse", PERSONS, "животное"),
    ("Q101352", "family name", PERSONS, "имя"),
    ("Q12308941", "male given name", PERSONS, "имя"),
    ("Q11879590", "female given name", PERSONS, "имя"),
    # Второй круг 11.12.2026 (размечено 93,5 %): частые классы хвоста, подписи сверены в тот же день. Слишком
    # общие («concept», «aspect», «term», «method») не берутся — категория по ним была бы наугад.
    ("Q577", "year", NEWS, "год"),
    ("Q47018478", "calendar month of a given year", NEWS, "год"),
    ("Q12909644", "political ideology", POLITICS, "понятие"),
    ("Q2135465", "legal term or legal concept", POLITICS, "понятие"),
    ("Q107359024", "class of election", POLITICS, "понятие"),
    ("Q11862829", "academic discipline", SCIENCE, "понятие"),
    ("Q65943", "theorem", SCIENCE, "понятие"),
    ("Q112826905", "class of anatomical entity", SCIENCE, "понятие"),
    ("Q22988604", "mythological Greek character", RELIGION, "персонаж"),
    ("Q2239243", "mythical creature", RELIGION, "персонаж"),
    ("Q23847174", "religious concept", RELIGION, "понятие"),
    ("Q167270", "trademark", TECH, "бренд"),
    ("Q23866334", "motorcycle model", TECH, "продукт"),
    ("Q15057021", "engine model", TECH, "продукт"),
    ("Q124078422", "weapon type", TECH, "продукт"),
    ("Q10929058", "product model", TECH, "продукт"),
    ("Q1288568", "modern language", HISTORY, "язык"),
    ("Q33742", "natural language", HISTORY, "язык"),
    ("Q33384", "dialect", HISTORY, "язык"),
    ("Q223393", "literary genre", HISTORY, "понятие"),
    ("Q3062294", "Latin phrase", HISTORY, "понятие"),
    ("Q113813711", "coin type", HISTORY, "понятие"),
    ("Q11415657", "professional name", PERSONS, "имя"),
    ("Q820477", "mine", PLACE, "место"),
    ("Q618123", "geographical feature", PLACE, "место"),
    ("Q811979", "built structure", PLACE, "место"),
    ("Q728937", "railway line", PLACE, "место"),
    ("Q2221906", "geographic location", PLACE, "место"),
    ("Q6256", "country", PLACE, "место"),
    ("Q3624078", "sovereign state", PLACE, "место"),
    ("Q132241", "festival", RELIGION, "событие"),  # ниже «музыкального фестиваля»
    ("Q82821", "tradition", RELIGION, "событие"),
    ("Q1656682", "planned event", NEWS, "событие"),
    ("Q1190554", "occurrence", NEWS, "событие"),
    ("Q1530022", "religious organization", RELIGION, "организация"),
    ("Q43229", "organization", NEWS, "организация"),
    ("Q5", "human", PERSONS, "персона"),
)
PRIORITY = {anchor: i for i, (anchor, *_rest) in enumerate(ANCHORS)}
DEATH_WINDOW_DAYS = 7
CLASS_BATCH = 150
#: Пакетов между записями кэша: 20 × 150 = 3 000 классов — около двух минут работы службы.
SAVE_EVERY = 20


def class_anchors_path(data_dir: Path) -> Path:
    return wd.wikidata_dir(data_dir) / "class_anchors.parquet"


def anchors_query(classes: list[str]) -> str:
    values = " ".join(f"wd:{c}" for c in classes)
    anchors = " ".join(f"wd:{a}" for a, *_ in ANCHORS)
    return f"SELECT ?c ?a WHERE {{ VALUES ?c {{ {values} }} VALUES ?a {{ {anchors} }} ?c wdt:P279* ?a . }}"


def _ask_anchors(client, part: list[str]) -> list[tuple[str, str]] | None:
    """Пары (класс, опорный предок) или None, если служба не дала целого ответа за все попытки.

    WDQS при своём тайм-ауте отдаёт код 200 с оборванным JSON (11.12.2026: обрыв на 639 КБ) или рвёт
    соединение посреди тела (11.12.2026: `RemoteProtocolError`, incomplete chunked read) — это сбой ответа,
    а не пустой результат.
    """
    for attempt in range(wd.RETRIES):
        try:
            resp = client.post(wd.ENDPOINT, data={"query": anchors_query(part), "format": "json"})
        except httpx.TransportError:
            time.sleep(10 * (attempt + 1))
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(float(resp.headers.get("Retry-After", 0) or 0) or 10 * (attempt + 1))
            continue
        resp.raise_for_status()
        try:
            bindings = resp.json()["results"]["bindings"]
        except (ValueError, KeyError):
            time.sleep(10 * (attempt + 1))
            continue
        return [
            (b["c"]["value"].rsplit("/", 1)[-1], b["a"]["value"].rsplit("/", 1)[-1])
            for b in bindings
        ]
    return None


def _anchors_split(client, part: list[str]) -> tuple[list[pd.DataFrame], list[str]]:
    """Ответ на пакет; при сбое пакет делится пополам. Класс без ответа — в `failed`, не в «без опорных» (TM-5)."""
    rows = _ask_anchors(client, part)
    time.sleep(wd.GAP_S)
    if rows is None:
        if len(part) == 1:
            return [], part
        mid = len(part) // 2
        left, failed_l = _anchors_split(client, part[:mid])
        right, failed_r = _anchors_split(client, part[mid:])
        return left + right, failed_l + failed_r
    found = pd.DataFrame(rows, columns=["cls", "anchor"])
    missing = sorted(set(part) - set(found["cls"]))
    return [found, pd.DataFrame({"cls": missing, "anchor": None})], []


def fetch_class_anchors(data_dir: Path, classes: list[str]) -> pd.DataFrame:
    """Предки классов среди опорных; докачка в кэш, у класса без опорных — строка с пустым `anchor`.

    Кэш пишется каждые `SAVE_EVERY` пакетов: сбой посреди докачки не теряет спрошенное. Классы, на которые
    служба так и не ответила, в кэш не попадают и спрашиваются при следующем запуске.
    """
    path = class_anchors_path(data_dir)
    cached = pd.read_parquet(path) if path.is_file() else pd.DataFrame(columns=["cls", "anchor"])
    todo = sorted(set(classes) - set(cached["cls"]))
    settings = Settings.load()
    frames, failed = [cached], []

    def save() -> pd.DataFrame:
        table = pd.concat(frames, ignore_index=True).drop_duplicates()
        wm.write_parquet_atomic(table, path)
        return table

    with wm.make_client(settings.user_agent) as client:
        for n, start in enumerate(range(0, len(todo), CLASS_BATCH), 1):
            got, bad = _anchors_split(client, todo[start : start + CLASS_BATCH])
            frames += got
            failed += bad
            if n % SAVE_EVERY == 0:
                save()
                log.info("классов %d из %d; без ответа %d", min(start + CLASS_BATCH, len(todo)),
                         len(todo), len(failed))  # fmt: skip
    if failed:
        log.warning("без ответа службы %d классов — спросить повторным запуском", len(failed))
    return save()


#: Пакет классов в запросе прямых родителей: запрос без замыкания P279* лёгкий, 400 — как у `trends.wikidata`.
PARENT_BATCH = 400


def parents_path(data_dir: Path) -> Path:
    return wd.wikidata_dir(data_dir) / "class_parents.parquet"


def parents_query(classes: list[str]) -> str:
    values = " ".join(f"wd:{c}" for c in classes)
    return f"SELECT ?c ?p WHERE {{ VALUES ?c {{ {values} }} ?c wdt:P279 ?p . }}"


def _ask_parents(client, part: list[str]) -> list[tuple[str, str]] | None:
    for attempt in range(wd.RETRIES):
        try:
            resp = client.post(wd.ENDPOINT, data={"query": parents_query(part), "format": "json"})
        except httpx.TransportError:
            time.sleep(10 * (attempt + 1))
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(float(resp.headers.get("Retry-After", 0) or 0) or 10 * (attempt + 1))
            continue
        resp.raise_for_status()
        try:
            bindings = resp.json()["results"]["bindings"]
        except (ValueError, KeyError):
            time.sleep(10 * (attempt + 1))
            continue
        return [
            (b["c"]["value"].rsplit("/", 1)[-1], b["p"]["value"].rsplit("/", 1)[-1])
            for b in bindings
        ]
    return None


def superclass_graph(data_dir: Path, classes: list[str]) -> pd.DataFrame:
    """Прямые родители (P279) всех классов и их предков — обход по уровням с кэшем (cls, parent; пусто — корень)."""
    path = parents_path(data_dir)
    graph = pd.read_parquet(path) if path.is_file() else pd.DataFrame(columns=["cls", "parent"])
    settings = Settings.load()
    frontier = sorted(set(classes) - set(graph["cls"]))
    level = 0
    with wm.make_client(settings.user_agent) as client:
        while frontier:
            level += 1
            frames = [graph]
            for start in range(0, len(frontier), PARENT_BATCH):
                part = frontier[start : start + PARENT_BATCH]
                rows = _ask_parents(client, part)
                if rows is None:
                    log.warning(
                        "уровень %d: пакет без ответа (%d классов) — спросить повторным запуском",
                        level,
                        len(part),
                    )
                    continue
                got = pd.DataFrame(rows, columns=["cls", "parent"])
                roots = sorted(set(part) - set(got["cls"]))
                frames += [got, pd.DataFrame({"cls": roots, "parent": None})]
                time.sleep(wd.GAP_S)
            graph = pd.concat(frames, ignore_index=True).drop_duplicates()
            wm.write_parquet_atomic(graph, path)
            known = set(graph["cls"])
            frontier = sorted(set(graph["parent"].dropna()) - known)
            log.info(
                "уровень %d: классов в графе %d, новых родителей %d",
                level,
                len(known),
                len(frontier),
            )
    return graph


def anchors_from_graph(graph: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """(cls, anchor) — опорные среди самого класса и всех его предков; класс без опорных — пустой `anchor`.

    Обход в ширину от каждого класса со своим множеством посещённых: циклы P279 в Wikidata обход не зацикливают.
    """
    parents = graph.dropna(subset=["parent"]).groupby("cls")["parent"].agg(list).to_dict()
    anchor_set = {a for a, *_ in ANCHORS}
    rows = []
    for cls in classes:
        seen, stack, found = {cls}, [cls], set()
        while stack:
            node = stack.pop()
            if node in anchor_set:
                found.add(node)
            for parent in parents.get(node, ()):
                if parent not in seen:
                    seen.add(parent)
                    stack.append(parent)
        rows += [(cls, a) for a in sorted(found)] or [(cls, None)]
    return pd.DataFrame(rows, columns=["cls", "anchor"])


#: Пакет в wbgetentities — предел API (50 идентификаторов).
ENTITY_BATCH = 50
API = "https://www.wikidata.org/w/api.php"


def redirects_path(data_dir: Path) -> Path:
    return wd.wikidata_dir(data_dir) / "redirects.parquet"


def resolve_redirects(data_dir: Path, qids: list[str]) -> dict[str, str]:
    """QID → цель перенаправления (элемент слит с другим); спрошенные кэшируются, не-перенаправления — пустая цель."""
    path = redirects_path(data_dir)
    cached = pd.read_parquet(path) if path.is_file() else pd.DataFrame(columns=["qid", "target"])
    todo = sorted(set(qids) - set(cached["qid"]))
    frames = [cached]
    settings = Settings.load()
    with wm.make_client(settings.user_agent) as client:
        for start in range(0, len(todo), ENTITY_BATCH):
            part = todo[start : start + ENTITY_BATCH]
            params = {
                "action": "wbgetentities",
                "ids": "|".join(part),
                "props": "info",
                "format": "json",
            }
            for attempt in range(wd.RETRIES):
                try:
                    resp = client.get(API, params=params)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(
                            float(resp.headers.get("Retry-After", 0) or 0) or 5 * (attempt + 1)
                        )
                        continue
                    resp.raise_for_status()
                    entities = resp.json()["entities"]
                    break
                except (httpx.TransportError, ValueError, KeyError):
                    time.sleep(5 * (attempt + 1))
            else:
                log.warning("пакет без ответа (%d QID) — спросить повторным запуском", len(part))
                continue
            rows = [(q, entities.get(q, {}).get("redirects", {}).get("to")) for q in part]
            frames.append(pd.DataFrame(rows, columns=["qid", "target"]))
            time.sleep(wd.GAP_S / 5)
    table = pd.concat(frames, ignore_index=True).drop_duplicates("qid")
    wm.write_parquet_atomic(table, path)
    return table.dropna(subset=["target"]).set_index("qid")["target"].to_dict()


def label(
    episodes: pd.DataFrame, claims: pd.DataFrame, class_anchors: pd.DataFrame
) -> pd.DataFrame:
    """Категория и класс сущности для эпизодов (`qid, episode_start`) по свойствам и предкам классов."""
    meta = {a: (cat, ent) for a, _lbl, cat, ent in ANCHORS}
    p31 = claims.loc[claims["prop"] == "P31", ["qid", "value"]].rename(columns={"value": "cls"})
    linked = p31.merge(class_anchors.dropna(subset=["anchor"]), on="cls")
    linked["rank"] = linked["anchor"].map(PRIORITY)
    best = linked.sort_values("rank").drop_duplicates("qid")[["qid", "anchor"]]
    best["category"] = best["anchor"].map(lambda a: meta[a][0])
    best["entity_class"] = best["anchor"].map(lambda a: meta[a][1])
    out = episodes[["qid", "episode_start"]].merge(best, on="qid", how="left")
    out["rule"] = out["anchor"].map(lambda a: "class" if isinstance(a, str) else "none")

    sport = set(claims.loc[claims["prop"] == "P641", "qid"])
    by_sport = (
        out["qid"].isin(sport) & (out["entity_class"] != "персона") & (out["category"] != SERVICE)
    )
    out.loc[by_sport, ["category", "rule"]] = [SPORT, "P641"]

    deaths = claims.loc[claims["prop"] == "P570", ["qid", "value"]]
    deaths = deaths.assign(
        died=pd.to_datetime(deaths["value"], errors="coerce", utc=True).dt.tz_localize(None)
    )
    out = out.merge(deaths.groupby("qid")["died"].max(), on="qid", how="left")
    start = pd.to_datetime(out["episode_start"])
    near = (out["died"] <= start) & (out["died"] >= start - pd.Timedelta(days=DEATH_WINDOW_DAYS))
    is_person = out["anchor"] == "Q5"
    out.loc[is_person & near, ["category", "rule"]] = [DEATHS, "P570"]

    place = out["category"] == PLACE
    out.loc[place, ["category", "rule"]] = [NEWS, "place"]
    return out.drop(columns=["died"])


def coverage(labelled: pd.DataFrame) -> tuple[float, pd.Series]:
    """(доля размеченных без служебных, доли категорий)."""
    real = labelled[labelled["category"] != SERVICE]
    share = real["category"].notna().mean() if len(real) else 0.0
    return float(share), real["category"].value_counts(normalize=True, dropna=False)


def main(theta: int = 90) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data_dir = Settings.load().data_dir
    claims = pd.read_parquet(wd.wikidata_dir(data_dir) / "claims.parquet")
    asked = set(pd.read_parquet(wd.wikidata_dir(data_dir) / "asked.parquet")["qid"])
    # Перенаправление (элемент слит с другим) размечается по свойствам цели (11.12.2026: 6 из 50 голых — такие).
    redirects = resolve_redirects(data_dir, sorted(asked - set(claims["qid"])))
    missing = sorted(set(redirects.values()) - set(claims["qid"]))
    if missing:
        with wm.make_client(Settings.load().user_agent) as client:
            got = [
                wd.fetch(client, missing[i : i + wd.BATCH])
                for i in range(0, len(missing), wd.BATCH)
            ]
        claims = pd.concat([claims, *got], ignore_index=True)
    moved = pd.DataFrame({"src": list(redirects), "qid": list(redirects.values())}).merge(
        claims, on="qid"
    )
    claims = pd.concat(
        [claims, moved.drop(columns="qid").rename(columns={"src": "qid"})], ignore_index=True
    )
    # Явление без P31 — само класс (у него P279): размечается по своим предкам, правило «P279» (11.12.2026: у
    # 42 421 из 85 181 неразмеченного эпизода θ90 нет P31, это понятия вроде «кинематографический приём»).
    with_p31 = set(claims.loc[claims["prop"] == "P31", "qid"])
    as_class = sorted(asked - with_p31)
    claims = pd.concat(
        [claims, pd.DataFrame({"qid": as_class, "prop": "P31", "value": as_class})],
        ignore_index=True,
    )
    classes = sorted(claims.loc[claims["prop"] == "P31", "value"].unique())
    anchors = anchors_from_graph(superclass_graph(data_dir, classes), classes)
    wm.write_parquet_atomic(anchors, class_anchors_path(data_dir))
    episodes = pd.read_parquet(
        registry_path(data_dir, theta), columns=["qid", "episode_start", "t0"]
    )
    episodes = episodes[episodes["t0"].notna() & episodes["qid"].isin(asked)]
    labelled = label(episodes, claims, anchors)
    by_subclass = labelled["qid"].isin(as_class) & (labelled["rule"] == "class")
    labelled.loc[by_subclass, "rule"] = "P279"
    out = scope.world_dir(data_dir) / "trends" / f"categories_theta={theta}.parquet"
    wm.write_parquet_atomic(labelled, out)
    share, dist = coverage(labelled)
    sys.stdout.write(f"{out}: эпизодов {len(labelled)}; служебных {(labelled['category'] == SERVICE).mean():.1%}; "
                     f"размечено {share:.1%}\n{dist.round(3).to_string()}\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
