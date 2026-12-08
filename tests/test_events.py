"""События: окно тишины, подтверждение S1, присутствие страны, шум у порога, общее событие, границы месяцев.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: панели собраны вручную или из генератора с
фиксированным зерном.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from identity import qid as qid_mod
from measure import events as ev
from measure import presence as pr

START = date(2024, 1, 1)
CALENDAR = pd.date_range(START, periods=400, freq="D", name="day")


def day(n: int) -> pd.Timestamp:
    return pd.Timestamp(START + timedelta(days=n))


def rows(spec: list[tuple[int, str, int, int]]) -> pd.DataFrame:
    """spec: (день, страна, QID, просмотры)."""
    return pd.DataFrame(
        [{"day": day(n), "country_code": c, "qid": q, "views": v} for n, c, q, v in spec]
    )


def all_eligible(countries=("BE", "US")) -> pd.DataFrame:
    return pd.DataFrame(True, index=CALENDAR, columns=list(countries))


def run(spec, theta=100, eligible=None) -> pd.DataFrame:
    return ev.find_events(rows(spec), theta, eligible if eligible is not None else all_eligible())


def days_of(df: pd.DataFrame, q: int) -> list[int]:
    sub = df[df["qid"] == q]
    return sorted((sub["day"] - day(0)).dt.days.tolist())


def test_quiet_window_boundary() -> None:
    # день 40 и 68 (разрыв 28 — внутри окна), 40 и 69 (разрыв 29 — окно тишины пройдено)
    out = run([(40, "BE", 1, 150), (68, "BE", 1, 150), (40, "BE", 2, 150), (69, "BE", 2, 150)])
    assert days_of(out, 1) == [40]
    assert days_of(out, 2) == [40, 69]


def test_confirmation_needs_a_second_day_within_two() -> None:
    out = run(
        [
            (40, "BE", 1, 150),  # один день — не подтверждено
            (40, "BE", 2, 150), (41, "BE", 2, 150),  # подтверждено на следующий день
            (40, "BE", 3, 150), (42, "BE", 3, 150),  # подтверждено через день
            (40, "BE", 4, 150), (43, "BE", 4, 150),  # слишком поздно
        ]
    )  # fmt: skip
    conf = out.set_index("qid")["confirmed_day"]
    assert pd.isna(conf[1]) and pd.isna(conf[4])
    assert conf[2] == day(41) and conf[3] == day(42)


def test_below_threshold_is_not_an_event() -> None:
    assert run([(40, "BE", 1, 99)]).empty


def test_ineligible_country_has_no_events() -> None:
    el = all_eligible()
    el.loc[day(40) : day(60), "BE"] = False
    out = run([(40, "BE", 1, 150), (45, "US", 2, 150)], eligible=el)
    assert out["country_code"].tolist() == ["US"]


def test_country_specific_threshold() -> None:
    out = run([(40, "BE", 1, 150), (40, "US", 2, 150)], theta={"BE": 100, "US": 300})
    assert out["country_code"].tolist() == ["BE"]


def test_s1_cuts_noise_events_about_ninefold_but_not_to_zero() -> None:
    # страница на θ − 30 с шумом σ = 18,2: S0 даёт ≈ 4,3 ложных события в год (расчёт LITERATURA §2),
    # S1 — ≈ 0,43 (= 4,3 · P(ещё один день ≥ θ из двух)): в ≈ 9–10 раз меньше, но не ноль
    rng = np.random.default_rng(7)
    theta, pages, ndays = 200, 1500, 365
    noisy = np.rint(rng.normal(theta - 30, 18.2, size=(pages, ndays))).astype(int)
    p_idx, d_idx = np.nonzero(noisy >= theta)
    df = pd.DataFrame(
        {"day": CALENDAR[d_idx], "country_code": "BE", "qid": p_idx, "views": noisy[p_idx, d_idx]}
    )
    out = ev.find_events(df, theta, all_eligible())
    s0 = out[out["day"] >= day(28)]
    per_page_year = len(s0) / pages / ((ndays - 28) / 365)
    s1_per_page_year = s0["confirmed_day"].notna().sum() / pages / ((ndays - 28) / 365)
    assert 3.0 < per_page_year < 5.5
    assert 0.2 < s1_per_page_year < 0.7  # не ноль: шум сам подтверждает себя в ≈ 10 % случаев
    assert s1_per_page_year < 0.15 * per_page_year


def test_common_event_flags_use_confirmed_events_for_s1() -> None:
    out = run(
        [
            (40, "BE", 1, 150), (41, "BE", 1, 150),  # подтверждено
            (40, "US", 1, 150),  # то же явление, тот же день, но не подтверждено
            (40, "BE", 2, 150),  # единственная страна
        ]
    )  # fmt: skip
    out = ev.add_common_flags(out)
    q1 = out[out["qid"] == 1].set_index("country_code")
    assert q1["common_s0"].all()  # среди кандидатов — две страны
    assert not q1["common_s1"].any()  # среди подтверждённых — одна
    assert not out[out["qid"] == 2]["common_s0"].any()


def panel_month(data_dir, month: str, spec) -> None:
    df = rows(spec)
    df["qid"] = "Q" + df["qid"].astype(str)
    df["n_projects"] = 1
    df["n_rows"] = 1
    qid_mod.write_atomic(df, qid_mod.panel_path(data_dir, month))


def test_build_month_handles_month_boundary(tmp_path) -> None:
    # явление появилось 31.03, подтверждено 01.04: событие ровно одно и в марте
    last_march = (date(2024, 3, 31) - START).days
    panel_month(tmp_path, "2024-03", [(last_march, "BE", 5, 150)])
    panel_month(tmp_path, "2024-04", [(last_march + 1, "BE", 5, 150)])
    present = pd.DataFrame(True, index=CALENDAR, columns=["BE"])
    elig = pr.eligible_event_days(present, 28, max_missing=7)
    c3 = ev.build_month(tmp_path, "2024-03", {"100": 100}, elig, ("BE",))
    c4 = ev.build_month(tmp_path, "2024-04", {"100": 100}, elig, ("BE",))
    assert c3["100"] == 1 and c4["100"] == 0
    march = pd.read_parquet(ev.theta_dir(tmp_path, "100") / "month=2024-03.parquet")
    assert march["qid"].tolist() == ["Q5"] and march["confirmed_day"].notna().all()


def test_country_thresholds_use_only_present_days(tmp_path) -> None:
    # BE: просмотры 90…189 по 1 на значение, в дни присутствия; в «непрезентные» дни — огромные
    good = [(n, "BE", v, 90 + v) for n in range(3) for v in range(100)]
    bad = [(10, "BE", v, 50_000) for v in range(100)]
    panel_month(tmp_path, "2024-01", good + bad)
    present = pd.DataFrame(False, index=CALENDAR, columns=["BE"])
    present.loc[day(0) : day(2), "BE"] = True
    out = ev.country_thresholds(tmp_path, ("BE",), present, q=0.9)
    assert out == {"BE": 179}
