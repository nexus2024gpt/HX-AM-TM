# Реестр источников критериев страны

Собирается командой `python -m scripts.check_sources` из списка `SOURCES` (`scripts/check_sources.py`);
руками не правится. Этап 1 концепции §12. Доступ — по ответу службы с датой (TM-12); 403 и 429 —
защита от программ, а не отсутствие данных. Лицензия — только сверенная, иначе «сверить».

Обращение: 2026-12-10. Источников 57; взятых критериев (Б, Пр, Пд) 115, без источника 0.

| доступ | источников |
|---|---|
| открыт, API | 10 |
| открыт | 27 |
| учётная запись — владелец | 5 |
| платно | 2 |
| приложение к статье | 5 |
| отчёты — перенос вручную | 5 |
| наши данные | 1 |
| расчёт из других критериев | 1 |
| справочник — составить | 1 |

| источник | критерии | доступ | лицензия | покрытие | ответ | адрес | примечание |
|---|---|---|---|---|---|---|---|
| наши данные Wikimedia (A, B, C) и их производные | O2 порог публикации Wikimedia, O3 присутствие по дням, O5 доля локального раздела, X4 ёмкость локального раздела, X5 тематический профиль, X6 скорость цикла внимания, X7 насыщенность повестки, T1 повестка | наши данные | сверить | 57 стран охвата; 06.02.2023–31.12.2025 | — | — | `countries.visibility`, `world.*` |
| расчёт из других критериев | G6 световой день, L5 языковое разнообразие, P3 национальные платформы, K10 блоки, K11 пояса, K12 сходство платформ, K13 религиозная близость, K14 культурная дистанция, T7 события платформ, C7 открытость новому | расчёт из других критериев | сверить | — | — | — | G6 — из G1; L5 — из L2; P3, K12 — из P1–P2; K10 — из H6; K11 — из G5; K13, K14 — расчёт; T7 — из A5–A7, P4; C7 — из C1 и Tellis et al. |
| справочник проекта | L4 письменность, G2 полушарие, G5 часовые пояса, H6 союзы и блоки | справочник — составить | сверить | — | — | — | письменность, полушарие, часовые пояса, союзы с датами; составляется из Wikidata, источник каждой строки — в справочнике |
| Всемирный банк, WDI | S10 электричество, S19 технологическое развитие как донор трендов, D4 урбанизация, D6 неравенство, E1 доход, E2 потребление, G7 остров, выход к морю, плотность, S15 электронная торговля | открыт, API | CC BY 4.0 | — | 200 | <https://api.worldbank.org/v2/country/DE/indicator/SP.URB.TOTL.IN.ZS?format=json&date=2023> | S15 — также Findex (тот же портал) |
| Всемирный банк, Climate Change Knowledge Portal | G4 сезонная погода | открыт | сверить | — | 403 — защита от программ, проверить вручную | <https://climateknowledgeportal.worldbank.org/> | — |
| Wikidata, SPARQL | H7 выборы, T2 события в стране, T5 спортивные турниры с участием страны | открыт, API | CC0 1.0 | — | 200 | <https://query.wikidata.org/sparql?query=ASK%7B%7D&format=json> | — |
| OONI, измерения блокировок | O1 блокировка Википедии, A6 блокировки сайтов и приложений | открыт, API | сверить | — | 200 | <https://api.ooni.io/api/v1/aggregation?probe_cc=TR&since=2024-01-01&until=2024-01-08&test_name=web_connectivity> | — |
| IODA, отключения интернета | A5 отключения интернета и соцсетей | открыт, API | сверить | — | 200 | <https://api.ioda.inetintel.cc.gatech.edu/v2/outages/events?from=1704067200&until=1706745600&entityType=country&entityCode=IN&limit=1> | — |
| Nager.Date, праздники | R3 календарь, T3 праздники, T4 школьные каникулы | открыт, API | сверить | — | 200 | <https://date.nager.at/api/v3/PublicHolidays/2024/DE> | T4 — школьные каникулы, в основном Европа |
| GDELT, события в новостях | T2 события в стране, T6 катастрофы | открыт, API | сверить | — | 429 — защита от программ, проверить вручную | <https://api.gdeltproject.org/api/v2/doc/doc?query=earthquake&mode=timelinevol&format=json&timespan=1w> | — |
| МВФ, DataMapper | E3 кризис | открыт, API | сверить | — | 403 — защита от программ, проверить вручную | <https://www.imf.org/external/datamapper/api/v1/NGDP_RPCH/DEU> | — |
| МОТ, ILOSTAT | E4 молодёжная безработица | открыт, API | сверить | — | 200 | <https://rplumber.ilo.org/data/indicator/?id=UNE_2EAP_SEX_AGE_RT_A&ref_area=DEU&timefrom=2023> | — |
| UNESCO UIS | X2 культурный экспорт, K16 обмен студентами | открыт, API | сверить | — | 200 | <https://api.uis.unesco.org/api/public/versions> | — |
| ООН, World Population Prospects | D1 население, D2 медианный возраст, D3 молодёжь | открыт | CC BY 3.0 IGO | — | 200 | <https://population.un.org/wpp/> | — |
| ООН DESA, International Migrant Stock | D9 эмиграция, K5 диаспора | открыт | сверить | 1990–2024 | 200 | <https://www.un.org/development/desa/pd/content/international-migrant-stock> | — |
| UNDP, Human Development Report | D5 образование, D7 гендерное равенство | открыт | сверить | — | 200 | <https://hdr.undp.org/data-center/documentation-and-downloads> | — |
| ITU, DataHub и ценовые корзины | S1 пользователи интернета, S2 мобильный широкополосный доступ, S5 стоимость доступа, S6 покрытие 4G/5G, S8 цифровые навыки, S9 разрыв город — село, S16 индекс развития ИКТ, O4 интенсивность использования Википедии | открыт | сверить | — | 403 — защита от программ, проверить вручную | <https://datahub.itu.int/> | O4 — вместе с нашими данными |
| StatCounter, доли поисковиков, соцсетей, устройств | S12 режим среды: мессенджеры или публичные ленты, S20 десктоп или мобильный трафик, P1 поисковики, P2 соцсети | открыт | сверить | — | 200 | <https://gs.statcounter.com/search-engine-market-share/all/germany> | — |
| V-Dem и Digital Society Project | A3 фильтрация интернета на практике, A4 цензура соцсетей на практике, A5 отключения интернета и соцсетей, A9 государственные медиа, H1 режим, H2 поляризация | открыт | CC BY-SA 4.0 | — | 200 | <https://v-dem.net/data/the-v-dem-dataset/> | — |
| Quality of Government (копия Freedom on the Net) | A1 свобода интернета | открыт | сверить | FOTN — 72 страны | 200 | <https://www.gu.se/en/quality-government/qog-data> | — |
| RSF, индекс свободы прессы | A2 свобода прессы | открыт | сверить | — | 200 | <https://rsf.org/en/index> | — |
| Access Now, #KeepItOn | A5 отключения интернета и соцсетей | открыт | сверить | — | 200 | <https://www.accessnow.org/keepiton-data/> | — |
| CEPII: GeoDist, Gravity, языки, BACI | L1 официальные языки, L2 разговорные языки, G1 координаты, соседство, H4 колониальные связи, K1 общий язык, K2 языковая дистанция, K3 расстояние, соседство, K4 колонии, K9 торговля | открыт | сверить | — | 200 | <https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8> | K2 — Melitz–Toubal (CEPII) и ASJP |
| ASJP, языковая дистанция | K2 языковая дистанция | открыт | сверить | — | 200 | <https://asjp.clld.org/> | — |
| CIA World Factbook | L1 официальные языки | открыт | сверить | — | 200 | <https://www.cia.gov/the-world-factbook/> | — |
| EF English Proficiency Index | L3 английский | открыт | сверить | — | 200 | <https://www.ef.com/wwen/epi/> | — |
| Social Connectedness Index (HDX) | K6 социальная связанность | открыт | сверить | — | 202 | <https://data.humdata.org/dataset/social-connectedness-index> | — |
| UCDP, вооружённые конфликты | H3 конфликт, война | открыт | сверить | — | 200 | <https://ucdp.uu.se/downloads/> | — |
| UN Tourism, статистика туризма | E6 туризм в экономике, K7 туризм | открыт | сверить | — | 200 | <https://www.untourism.int/tourism-statistics/tourism-statistics-database> | — |
| OpenFlights, маршруты | K8 авиасообщение | открыт | сверить | — | 200 | <https://openflights.org/data.php> | маршруты не обновляются с 2014 года |
| UNCTADstat | S15 электронная торговля | открыт | сверить | — | 200 | <https://unctadstat.unctad.org/> | — |
| Network Readiness Index | S18 сетевая готовность | открыт | сверить | 127 стран | 200 | <https://networkreadinessindex.org/> | — |
| WIPO, Global Innovation Index | S19 технологическое развитие как донор трендов | открыт | сверить | — | 200 | <https://www.wipo.int/global_innovation_index/en/> | — |
| DESI (только ЕС) | S8 цифровые навыки | открыт | сверить | — | 200 | <https://digital-decade-desi.digital-strategy.ec.europa.eu/> | — |
| Ookla Speedtest Global Index | S7 скорость интернета | открыт | сверить | — | 200 | <https://www.speedtest.net/global-index> | — |
| Media Ownership Monitor | M3 концентрация собственности | открыт | сверить | — | 200 | <https://www.mom-gmr.org/> | — |
| статистика Wikimedia | X4 ёмкость локального раздела | открыт, API | сверить | — | 200 | <https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/de.wikipedia/all-access/user/monthly/2024010100/2024020100> | — |
| Netflix Top 10 по странам | X1 своё против внешнего | открыт | сверить | — | 200 | <https://www.netflix.com/tudum/top10> | — |
| Spotify Charts по странам | X1 своё против внешнего | учётная запись — владелец | сверить | — | 200 | <https://charts.spotify.com/> | — |
| OSF: Хофстеде и Шварц | C1 Хофстеде, C3 Шварц | открыт | сверить | — | 200 | <https://osf.io/> | — |
| Alesina et al. 2003, фракционализация | D8 этническая фракционализация | приложение к статье | сверить | — | 200 | <https://www.anderson.ucla.edu/faculty_pages/romain.wacziarg/papersum.html> | — |
| Beck et al. 2018, климат Кёппена | G3 климат | приложение к статье | сверить | — | 200 | <https://www.gloh2o.org/koppen/> | — |
| Gelfand et al. 2011, жёсткость норм | C5 жёсткость норм | приложение к статье | сверить | 33 страны | 403 — защита от программ, проверить вручную | <https://www.science.org/doi/10.1126/science.1197754> | — |
| Tellis, Stremersch, Yin 2003, открытость новому | C7 открытость новому | приложение к статье | сверить | — | 403 — защита от программ, проверить вручную | <https://doi.org/10.1287/mksc.22.2.188.16041> | — |
| Brüggemann et al. 2014, медиасистемы | M4 политический параллелизм | приложение к статье | сверить | Запад | 403 — защита от программ, проверить вручную | <https://doi.org/10.1111/jcom.12127> | — |
| Oxford Internet Institute, инвентарь организованной манипуляции | A11 манипулируемость трендов | отчёты — перенос вручную | сверить | — | 200 | <https://demtech.oii.ox.ac.uk/research/posts/industrialized-disinformation/> | — |
| отчёты платформ о снятых сетях | A11 манипулируемость трендов | отчёты — перенос вручную | сверить | — | 200 | <https://transparency.meta.com/metasecurity/threat-reporting/> | — |
| справки сервисов о доступности по странам | P4 доступность глобальных сервисов, A7 уход и блокировка глобальных сервисов | отчёты — перенос вручную | сверить | — | — | — | ручная разметка по источникам, у каждой строки — ссылка и дата |
| Reuters Institute, Digital News Report | S14 роль ТВ и радио, S21 связка ТВ и соцсетей, M1 доверие к новостям, M2 структура источников новостей | отчёты — перенос вручную | сверить | 48 стран | 200 | <https://reutersinstitute.politics.ox.ac.uk/digital-news-report/2024> | — |
| DataReportal (Kepios, GWI) | S4 пользователи соцсетей, S11 время онлайн и в соцсетях, S12 режим среды: мессенджеры или публичные ленты, S13 короткое видео и алгоритмическая лента | отчёты — перенос вручную | сверить | — | 200 | <https://datareportal.com/reports/digital-2024-global-overview-report> | — |
| World Values Survey | C2 Инглхарт–Вельцель, C6 генерализованное доверие, R2 религиозность, H8 доверие к власти | учётная запись — владелец | сверить | — | 200 | <https://www.worldvaluessurvey.org/> | — |
| GSMA Mobile Connectivity Index | S3 смартфоны, S17 мобильная связанность | учётная запись — владелец | сверить | — | 200 | <https://www.mobileconnectivityindex.com/> | — |
| Pew Research Center, религия и смартфоны | R1 состав, R4 ограничения религии, S3 смартфоны | учётная запись — владелец | сверить | — | 200 | <https://www.pewresearch.org/religion/> | — |
| Gallup World Poll (частично) | R2 религиозность | платно | сверить | — | 200 | <https://www.gallup.com/analytics/349487/gallup-global-happiness-center.aspx> | — |
| Ethnologue | L2 разговорные языки | платно | сверить | — | 200 | <https://www.ethnologue.com/> | — |
| Евробарометр (ЕС) и переписи | L7 многоязычие | открыт | сверить | — | 200 | <https://europa.eu/eurobarometer/> | — |
| EM-DAT, катастрофы | T6 катастрофы | учётная запись — владелец | сверить | — | 200 | <https://www.emdat.be/> | — |
