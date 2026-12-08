"""Присутствие страны в окне: возвращение страны и пропуски источника не дают ложных «первых появлений».

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: таблицы покрытия собраны вручную.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from measure import presence as pr

START = date(2024, 1, 1)


def day(n: int) -> date:
    return START + timedelta(days=n)


def make_cov(spec: dict[str, dict[int, tuple[int, int]]]) -> pd.DataFrame:
    """spec: страна → {номер дня: (строк, минимальный просмотр)}."""
    rows = [
        {"day": pd.Timestamp(day(n)), "country_code": cc, "rows": r, "min_views": mv}
        for cc, days in spec.items()
        for n, (r, mv) in days.items()
    ]
    return pd.DataFrame(rows)


def full(n_days: int, rows: int = 500, floor: int = 90) -> dict[int, tuple[int, int]]:
    return dict.fromkeys(range(n_days), (rows, floor))


def test_first_window_days_are_never_eligible() -> None:
    cov = make_cov({"BE": full(40)})
    p = pr.presence_by_day(cov, {day(n) for n in range(40)}, day(0), day(39))
    ok = pr.eligible_event_days(p, window=28)["BE"]
    assert not ok.iloc[:28].any()  # окно [d-28, d-1] неполное: день 28 — первый годный
    assert ok.iloc[28:].all()


def test_returning_country_is_blocked_until_window_refills() -> None:
    # страна есть дни 0–29, нет дней 30–59, вернулась с дня 60
    spec = {"NL": {**full(30), **{n: (500, 90) for n in range(60, 100)}}}
    cov = make_cov(spec)
    p = pr.presence_by_day(cov, {day(n) for n in range(100)}, day(0), day(99))
    ok = pr.eligible_event_days(p, window=28)["NL"]
    assert ok.loc[pd.Timestamp(day(29))]  # до ухода — годен
    assert not ok.loc[
        pd.Timestamp(day(60)) : pd.Timestamp(day(87))
    ].any()  # возвращение: окно пустое
    assert ok.loc[pd.Timestamp(day(88))]  # через W дней после возвращения — снова годен


def test_stray_rows_are_not_presence() -> None:
    cov = make_cov({"NL": {n: (2, 90) for n in range(40)}, "BE": full(40)})
    p = pr.presence_by_day(cov, {day(n) for n in range(40)}, day(0), day(39))
    assert not p["NL"].any() and p["BE"].all()


def test_missing_remote_day_breaks_the_window() -> None:
    cov = make_cov({"DE": full(60)})
    loaded = {day(n) for n in range(60)} - {day(40)}  # день 40 источник не отдал
    p = pr.presence_by_day(cov, loaded, day(0), day(59))
    assert not p.at[pd.Timestamp(day(40)), "DE"]
    ok = pr.eligible_event_days(p, window=28)["DE"]
    assert not ok.loc[pd.Timestamp(day(41)) : pd.Timestamp(day(68 - 1))].any()
    assert ok.loc[pd.Timestamp(day(30))]  # до пропуска — годен


def test_small_published_set_with_raised_floor_is_not_presence() -> None:
    cov = make_cov(
        {"US": {n: (38_000, 450) for n in range(30)} | {n: (140_000, 90) for n in range(30, 80)}}
    )
    p = pr.presence_by_day(
        cov, {day(n) for n in range(80)}, day(0), day(79), pr.PresenceRules(not_before={})
    )
    assert not p["US"].iloc[:30].any() and p["US"].iloc[30:].all()


def test_not_before_cuts_a_country_start() -> None:
    cov = make_cov({"US": full(100)})
    rules = pr.PresenceRules(not_before={"US": day(50)})
    p = pr.presence_by_day(cov, {day(n) for n in range(100)}, day(0), day(99), rules)
    assert not p["US"].iloc[:50].any() and p["US"].iloc[50:].all()
    ok = pr.eligible_event_days(p, window=28)["US"]
    assert not ok.iloc[:78].any() and ok.iloc[78]  # старт + W


def test_present_in_window_single_question() -> None:
    cov = make_cov({"BE": full(40)})
    p = pr.presence_by_day(cov, {day(n) for n in range(40)}, day(0), day(39))
    assert pr.present_in_window(p, "BE", day(35), 28)
    assert not pr.present_in_window(p, "BE", day(10), 28)
    assert not pr.present_in_window(p, "ZZ", day(35), 28)


def test_presence_table_reasons_in_priority_order() -> None:
    cov = make_cov(
        {
            "BE": full(10),
            "NL": {n: (2, 90) for n in range(10)},  # единичные строки
            "FR": {n: (500, 450) for n in range(10)},  # повышенный порог
            "US": full(10),  # до not_before
        }
    )
    rules = pr.PresenceRules(not_before={"US": day(5)})
    loaded = {day(n) for n in range(10)} - {day(3)}
    t = pr.presence_table(cov, loaded, day(0), day(9), rules).set_index(["day", "country_code"])

    def reason(n: int, cc: str) -> str:
        return t.at[(pd.Timestamp(day(n)), cc), "reason"]

    assert reason(1, "BE") == "ok" and t.at[(pd.Timestamp(day(1)), "BE"), "present"]
    assert reason(1, "NL") == "few_rows"
    assert reason(1, "FR") == "high_min_views"
    assert reason(1, "US") == "before_full_set" and reason(6, "US") == "ok"
    assert reason(3, "BE") == "missing_remote"  # приоритет над всеми остальными
    assert list(t.reset_index().columns) == ["day", "country_code", "present", "reason"]


def test_country_absent_from_a_day_gets_few_rows() -> None:
    cov = make_cov({"BE": full(5), "UA": {0: (500, 90)}})
    t = pr.presence_table(cov, {day(n) for n in range(5)}, day(0), day(4)).set_index(
        ["day", "country_code"]
    )
    assert t.at[(pd.Timestamp(day(2)), "UA"), "reason"] == "few_rows"


def test_tolerance_forgives_single_holes_but_not_a_long_absence() -> None:
    # день 40 — восстановленный (минимум 450 у всех), страна отсутствовала дни 100–139
    spec = {
        "DE": {
            **{n: (500, 90) for n in range(0, 100)},
            **{n: (500, 90) for n in range(140, 200)},
            40: (500, 450),
        }
    }
    p = pr.presence_by_day(make_cov(spec), {day(n) for n in range(200)}, day(0), day(199))
    strict = pr.eligible_event_days(p, 28)["DE"]
    tolerant = pr.eligible_event_days(p, 28, max_missing=3)["DE"]
    one_hole = pd.Timestamp(day(60))  # день 40 в окне [32, 59]: строгое правило страну отключило
    assert not strict.loc[one_hole] and tolerant.loc[one_hole]
    back = pd.Timestamp(day(150))  # после 40 дней отсутствия в окне больше 3 дыр: отключена у обоих
    assert not strict.loc[back] and not tolerant.loc[back]
    assert tolerant.loc[pd.Timestamp(day(168))]  # окно [140, 167] полное: страна снова годна


def test_tolerance_bounds() -> None:
    p = pr.presence_by_day(make_cov({"BE": full(5)}), {day(n) for n in range(5)}, day(0), day(4))
    with pytest.raises(ValueError):
        pr.eligible_event_days(p, 5, max_missing=5)
    with pytest.raises(ValueError):
        pr.eligible_event_days(p, 5, max_missing=-1)


def test_window_must_be_positive() -> None:
    p = pr.presence_by_day(make_cov({"BE": full(5)}), {day(n) for n in range(5)}, day(0), day(4))
    with pytest.raises(ValueError):
        pr.eligible_event_days(p, window=0)
