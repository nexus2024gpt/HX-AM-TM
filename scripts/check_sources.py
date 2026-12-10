"""Реестр источников критериев страны: обращение к каждому и сборка `docs/ISTOCHNIKI.md` (концепция §12, этап 1).

    python -m scripts.check_sources            # обратиться ко всем источникам и пересобрать docs/ISTOCHNIKI.md
    python -m scripts.check_sources --offline  # пересобрать без обращений (ответы — «не проверено»)

Реестр собирается, а не пишется: источники, их критерии и адреса — в `SOURCES` ниже (один владелец, TM-2), а
документ выводится из него. Доступ утверждается по ответу службы, с датой (TM-12): «службы нет» — только
после обращения. Ответ 403 или 429 значит защиту от программ, а не отсутствие данных — такой источник
проверяется вручную. Лицензия пишется только сверенная; несверенная — «сверить» (не по памяти).

Полноту держит тест `tests/test_check_sources.py`: у каждого критерия реестра `docs/KRITERII-REESTR.md` с
вердиктом Б, Пр или Пд есть источник здесь.

@invariant: ключи и данные проекта в запросы не попадают; User-Agent обезличен
"""

from __future__ import annotations

import argparse
import re
import ssl
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "ISTOCHNIKI.md"
REGISTRY = ROOT / "docs" / "KRITERII-REESTR.md"
TAKEN = ("Б", "Пр", "Пд")

OPEN, OPEN_API, ACCOUNT, PAID, PAPER, REPORTS, OURS, DERIVED, REFERENCE = (
    "открыт",
    "открыт, API",
    "учётная запись — владелец",
    "платно",
    "приложение к статье",
    "отчёты — перенос вручную",
    "наши данные",
    "расчёт из других критериев",
    "справочник — составить",
)


@dataclass(frozen=True)
class Source:
    key: str
    name: str
    criteria: tuple[str, ...]
    access: str
    url: str = ""
    licence: str = ""
    coverage: str = ""
    note: str = ""


SOURCES: tuple[Source, ...] = (
    # --- наши данные и расчёт: внешнего обращения нет
    Source("ours", "наши данные Wikimedia (A, B, C) и их производные", ("O2", "O3", "O5", "X4", "X5", "X6", "X7", "T1"), OURS,
           coverage="57 стран охвата; 06.02.2023–31.12.2025", note="`countries.visibility`, `world.*`"),
    Source("derived", "расчёт из других критериев", ("G6", "L5", "P3", "K10", "K11", "K12", "K13", "K14", "T7", "C7"), DERIVED,
           note="G6 — из G1; L5 — из L2; P3, K12 — из P1–P2; K10 — из H6; K11 — из G5; K13, K14 — расчёт; T7 — из A5–A7, P4; C7 — из C1 и Tellis et al."),
    Source("reference", "справочник проекта", ("L4", "G2", "G5", "H6"), REFERENCE,
           note="письменность, полушарие, часовые пояса, союзы с датами; составляется из Wikidata, источник каждой строки — в справочнике"),
    # --- открытые данные с API
    Source("worldbank", "Всемирный банк, WDI", ("S10", "S19", "D4", "D6", "E1", "E2", "G7", "S15"), OPEN_API,
           "https://api.worldbank.org/v2/country/DE/indicator/SP.URB.TOTL.IN.ZS?format=json&date=2023", "CC BY 4.0",
           note="S15 — также Findex (тот же портал)"),
    Source("wb-cckp", "Всемирный банк, Climate Change Knowledge Portal", ("G4",), OPEN,
           "https://climateknowledgeportal.worldbank.org/"),
    Source("wikidata", "Wikidata, SPARQL", ("H7", "T2", "T5"), OPEN_API,
           "https://query.wikidata.org/sparql?query=ASK%7B%7D&format=json", "CC0 1.0"),
    Source("ooni", "OONI, измерения блокировок", ("O1", "A6"), OPEN_API,
           "https://api.ooni.io/api/v1/aggregation?probe_cc=TR&since=2024-01-01&until=2024-01-08&test_name=web_connectivity"),
    Source("ioda", "IODA, отключения интернета", ("A5",), OPEN_API,
           "https://api.ioda.inetintel.cc.gatech.edu/v2/outages/events?from=1704067200&until=1706745600&entityType=country&entityCode=IN&limit=1"),
    Source("nager", "Nager.Date, праздники", ("R3", "T3", "T4"), OPEN_API,
           "https://date.nager.at/api/v3/PublicHolidays/2024/DE", note="T4 — школьные каникулы, в основном Европа"),
    Source("gdelt", "GDELT, события в новостях", ("T2", "T6"), OPEN_API,
           "https://api.gdeltproject.org/api/v2/doc/doc?query=earthquake&mode=timelinevol&format=json&timespan=1w"),
    Source("imf", "МВФ, DataMapper", ("E3",), OPEN_API, "https://www.imf.org/external/datamapper/api/v1/NGDP_RPCH/DEU"),
    Source("ilo", "МОТ, ILOSTAT", ("E4",), OPEN_API, "https://rplumber.ilo.org/data/indicator/?id=UNE_2EAP_SEX_AGE_RT_A&ref_area=DEU&timefrom=2023"),
    Source("unesco", "UNESCO UIS", ("X2", "K16"), OPEN_API, "https://api.uis.unesco.org/api/public/versions"),
    Source("un-wpp", "ООН, World Population Prospects", ("D1", "D2", "D3"), OPEN, "https://population.un.org/wpp/",
           "CC BY 3.0 IGO"),
    Source("un-desa-migr", "ООН DESA, International Migrant Stock", ("D9", "K5"), OPEN,
           "https://www.un.org/development/desa/pd/content/international-migrant-stock", coverage="1990–2024"),
    Source("undp", "UNDP, Human Development Report", ("D5", "D7"), OPEN,
           "https://hdr.undp.org/data-center/documentation-and-downloads"),
    Source("itu", "ITU, DataHub и ценовые корзины", ("S1", "S2", "S5", "S6", "S8", "S9", "S16", "O4"), OPEN,
           "https://datahub.itu.int/", note="O4 — вместе с нашими данными"),
    Source("statcounter", "StatCounter, доли поисковиков, соцсетей, устройств", ("S12", "S20", "P1", "P2"), OPEN,
           "https://gs.statcounter.com/search-engine-market-share/all/germany"),
    Source("vdem", "V-Dem и Digital Society Project", ("A3", "A4", "A5", "A9", "H1", "H2"), OPEN,
           "https://v-dem.net/data/the-v-dem-dataset/", "CC BY-SA 4.0"),
    Source("qog", "Quality of Government (копия Freedom on the Net)", ("A1",), OPEN,
           "https://www.gu.se/en/quality-government/qog-data", coverage="FOTN — 72 страны"),
    Source("rsf", "RSF, индекс свободы прессы", ("A2",), OPEN, "https://rsf.org/en/index"),
    Source("accessnow", "Access Now, #KeepItOn", ("A5",), OPEN, "https://www.accessnow.org/keepiton-data/"),
    Source("cepii", "CEPII: GeoDist, Gravity, языки, BACI", ("L1", "L2", "G1", "H4", "K1", "K2", "K3", "K4", "K9"), OPEN,
           "https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8",
           note="K2 — Melitz–Toubal (CEPII) и ASJP"),
    Source("asjp", "ASJP, языковая дистанция", ("K2",), OPEN, "https://asjp.clld.org/"),
    Source("factbook", "CIA World Factbook", ("L1",), OPEN, "https://www.cia.gov/the-world-factbook/"),
    Source("ef-epi", "EF English Proficiency Index", ("L3",), OPEN, "https://www.ef.com/wwen/epi/"),
    Source("fb-sci", "Social Connectedness Index (HDX)", ("K6",), OPEN,
           "https://data.humdata.org/dataset/social-connectedness-index"),
    Source("ucdp", "UCDP, вооружённые конфликты", ("H3",), OPEN, "https://ucdp.uu.se/downloads/"),
    Source("un-tourism", "UN Tourism, статистика туризма", ("E6", "K7"), OPEN,
           "https://www.untourism.int/tourism-statistics/tourism-statistics-database"),
    Source("openflights", "OpenFlights, маршруты", ("K8",), OPEN, "https://openflights.org/data.php",
           note="маршруты не обновляются с 2014 года"),
    Source("unctad", "UNCTADstat", ("S15",), OPEN, "https://unctadstat.unctad.org/"),
    Source("nri", "Network Readiness Index", ("S18",), OPEN, "https://networkreadinessindex.org/", coverage="127 стран"),
    Source("wipo", "WIPO, Global Innovation Index", ("S19",), OPEN, "https://www.wipo.int/global_innovation_index/en/"),
    Source("desi", "DESI (только ЕС)", ("S8",), OPEN, "https://digital-decade-desi.digital-strategy.ec.europa.eu/"),
    Source("ookla", "Ookla Speedtest Global Index", ("S7",), OPEN, "https://www.speedtest.net/global-index"),
    Source("mom", "Media Ownership Monitor", ("M3",), OPEN, "https://www.mom-gmr.org/"),
    Source("wikistats", "статистика Wikimedia", ("X4",), OPEN_API,
           "https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/de.wikipedia/all-access/user/monthly/2024010100/2024020100"),
    Source("netflix", "Netflix Top 10 по странам", ("X1",), OPEN, "https://www.netflix.com/tudum/top10"),
    Source("spotify", "Spotify Charts по странам", ("X1",), ACCOUNT, "https://charts.spotify.com/"),
    Source("osf-culture", "OSF: Хофстеде и Шварц", ("C1", "C3"), OPEN, "https://osf.io/"),
    Source("alesina", "Alesina et al. 2003, фракционализация", ("D8",), PAPER,
           "https://www.anderson.ucla.edu/faculty_pages/romain.wacziarg/papersum.html"),
    Source("koppen", "Beck et al. 2018, климат Кёппена", ("G3",), PAPER, "https://www.gloh2o.org/koppen/"),
    Source("gelfand", "Gelfand et al. 2011, жёсткость норм", ("C5",), PAPER,
           "https://www.science.org/doi/10.1126/science.1197754", coverage="33 страны"),
    Source("tellis", "Tellis, Stremersch, Yin 2003, открытость новому", ("C7",), PAPER,
           "https://doi.org/10.1287/mksc.22.2.188.16041"),
    Source("bruggemann", "Brüggemann et al. 2014, медиасистемы", ("M4",), PAPER,
           "https://doi.org/10.1111/jcom.12127", coverage="Запад"),
    Source("oii", "Oxford Internet Institute, инвентарь организованной манипуляции", ("A11",), REPORTS,
           "https://demtech.oii.ox.ac.uk/research/posts/industrialized-disinformation/"),
    Source("platform-reports", "отчёты платформ о снятых сетях", ("A11",), REPORTS,
           "https://transparency.meta.com/metasecurity/threat-reporting/"),
    Source("services", "справки сервисов о доступности по странам", ("P4", "A7"), REPORTS,
           note="ручная разметка по источникам, у каждой строки — ссылка и дата"),
    Source("reuters-dnr", "Reuters Institute, Digital News Report", ("S14", "S21", "M1", "M2"), REPORTS,
           "https://reutersinstitute.politics.ox.ac.uk/digital-news-report/2024", coverage="48 стран"),
    Source("datareportal", "DataReportal (Kepios, GWI)", ("S4", "S11", "S12", "S13"), REPORTS,
           "https://datareportal.com/reports/digital-2024-global-overview-report"),
    Source("wvs", "World Values Survey", ("C2", "C6", "R2", "H8"), ACCOUNT, "https://www.worldvaluessurvey.org/"),
    Source("gsma", "GSMA Mobile Connectivity Index", ("S3", "S17"), ACCOUNT, "https://www.mobileconnectivityindex.com/"),
    Source("pew", "Pew Research Center, религия и смартфоны", ("R1", "R4", "S3"), ACCOUNT,
           "https://www.pewresearch.org/religion/"),
    Source("gallup", "Gallup World Poll (частично)", ("R2",), PAID, "https://www.gallup.com/analytics/349487/gallup-global-happiness-center.aspx"),
    Source("ethnologue", "Ethnologue", ("L2",), PAID, "https://www.ethnologue.com/"),
    Source("eurobarometer", "Евробарометр (ЕС) и переписи", ("L7",), OPEN, "https://europa.eu/eurobarometer/"),
    Source("emdat", "EM-DAT, катастрофы", ("T6",), ACCOUNT, "https://www.emdat.be/"),
)  # fmt: skip


def taken_criteria(path: Path = REGISTRY) -> dict[str, str]:
    """Код → название для критериев реестра с вердиктом Б, Пр, Пд."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 7 and re.fullmatch(r"[A-Z]{1,2}\d{1,2}", cells[0]):
            verdict = cells[3].replace("*", "").split()[0] if cells[3] else ""
            if verdict in TAKEN:
                out[cells[0]] = cells[1].replace("*", "")
    return out


def uncovered(sources: tuple[Source, ...] = SOURCES, path: Path = REGISTRY) -> list[str]:
    covered = {c for s in sources for c in s.criteria}
    return sorted(set(taken_criteria(path)) - covered)


def probe(url: str) -> str:
    """Ответ службы одной строкой: код и, для отказа, что он значит."""
    import httpx

    try:
        with httpx.Client(
            verify=ssl.create_default_context(),
            timeout=40,
            follow_redirects=True,
            headers={"User-Agent": "research-client/1.0"},
        ) as client:
            code = client.get(url).status_code
    except httpx.HTTPError as exc:
        return f"нет ответа ({exc.__class__.__name__})"
    if code in (401, 403, 429):
        return f"{code} — защита от программ, проверить вручную"
    return str(code)


def render(results: dict[str, str], day: str) -> str:
    names = taken_criteria()
    lines = [
        "# Реестр источников критериев страны",
        "",
        "Собирается командой `python -m scripts.check_sources` из списка `SOURCES` (`scripts/check_sources.py`);",
        "руками не правится. Этап 1 концепции §12. Доступ — по ответу службы с датой (TM-12); 403 и 429 —",
        "защита от программ, а не отсутствие данных. Лицензия — только сверенная, иначе «сверить».",
        "",
        f"Обращение: {day}. Источников {len(SOURCES)}; взятых критериев (Б, Пр, Пд) {len(names)}, без "
        f"источника {len(uncovered())}.",
        "",
        "| доступ | источников |",
        "|---|---|",
    ]
    for access in (OPEN_API, OPEN, ACCOUNT, PAID, PAPER, REPORTS, OURS, DERIVED, REFERENCE):
        lines.append(f"| {access} | {sum(s.access == access for s in SOURCES)} |")
    lines += [
        "",
        "| источник | критерии | доступ | лицензия | покрытие | ответ | адрес | примечание |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in SOURCES:
        crit = ", ".join(f"{c} {names.get(c, '?')}" for c in s.criteria)
        answer = results.get(s.key, "—" if not s.url else "не проверено")
        url = f"<{s.url}>" if s.url else "—"
        lines.append(
            f"| {s.name} | {crit} | {s.access} | {s.licence or 'сверить'} | {s.coverage or '—'} | "
            f"{answer} | {url} | {s.note or '—'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Реестр источников: обращение и сборка документа")
    ap.add_argument("--offline", action="store_true", help="без обращений")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    results = {}
    if not args.offline:
        for s in SOURCES:
            if s.url:
                results[s.key] = probe(s.url)
                print(f"{s.key}: {results[s.key]}")
    DOC.write_text(render(results, date.today().isoformat()), encoding="utf-8", newline="\n")
    missing = uncovered()
    print(f"{DOC}: источников {len(SOURCES)}; критериев без источника {len(missing)} {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
