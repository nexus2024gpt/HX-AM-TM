"""Живой журнал: резерв 01.01–31.05.2026 не читается, окно с 01.06.2026, исходы, сверка замороженной модели.

СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ ТЕСТОВ — не данные Wikimedia: снимки, манифест, панель и события собраны вручную.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from collect import wikimedia as wm
from live import cycle as lc
from live import window as win
from p0002 import bounds as bd

T = pd.Timestamp


def write_day(data_dir, day: date, rows: list[tuple[str, str, int]]) -> None:
    path = wm.snapshot_path(data_dir, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["country_code", "qid", "views"]).assign(
        project="x", page_id=1
    ).to_parquet(path)
    with wm.manifest_path(data_dir).open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"day": day.isoformat(), "status": "ok", "rows_total": len(rows)}) + "\n"
        )


# ---------- резерв ----------


@pytest.mark.parametrize("day", [date(2026, 1, 1), date(2026, 3, 15), date(2026, 5, 31)])
def test_reserve_days_are_refused(day) -> None:
    with pytest.raises(win.ReserveError):
        win.check_day(day)


def test_days_before_the_live_window_are_refused_and_june_is_fine() -> None:
    with pytest.raises(win.ReserveError):
        win.check_day(date(2025, 12, 31))
    win.check_day(date(2026, 6, 1))


def test_reserve_snapshot_is_never_opened(tmp_path) -> None:
    write_day(
        tmp_path, date(2026, 5, 31), [("DE", "Q1", 999)]
    )  # резерв: снимок есть, но не читается
    write_day(tmp_path, date(2026, 6, 1), [("DE", "Q1", 100)])
    cov = win.coverage(tmp_path, date(2026, 6, 1))
    assert set(cov["day"]) == {T("2026-06-01")}
    assert win.ok_days(tmp_path, date(2026, 6, 1)) == [date(2026, 6, 1)]


def test_panel_loader_clamps_start_to_the_live_window(tmp_path) -> None:
    path = win.panel_path(tmp_path, "2026-06")
    path.parent.mkdir(parents=True)
    pd.DataFrame({"day": pd.to_datetime(["2026-06-01", "2026-06-02"]), "country_code": "DE", "qid": "Q1",
                  "views": [100, 200], "n_projects": 1, "n_rows": 1}).to_parquet(path)  # fmt: skip
    rows = win.load_panel(tmp_path, date(2026, 1, 1), date(2026, 6, 30))
    assert rows["day"].min() == T("2026-06-01")


def test_presence_starts_at_the_live_window(tmp_path) -> None:
    for d in pd.date_range("2026-06-01", "2026-06-05"):
        write_day(tmp_path, d.date(), [(c, f"Q{i}", 100) for c in bd.COUNTRIES for i in range(120)])
    cov = win.coverage(tmp_path, date(2026, 6, 5))
    p = win.presence(tmp_path, cov, date(2026, 6, 5))
    assert p.index.min() == T("2026-06-01") and p.all().all()


def test_coverage_appends_only_new_days(tmp_path) -> None:
    write_day(tmp_path, date(2026, 6, 1), [("DE", "Q1", 100)])
    win.coverage(tmp_path, date(2026, 6, 1))
    write_day(tmp_path, date(2026, 6, 2), [("DE", "Q1", 100), ("DE", "Q2", 100)])
    cov = win.coverage(tmp_path, date(2026, 6, 2))
    assert cov.set_index("day").loc[T("2026-06-02"), "rows"] == 2 and len(cov) == 2


# ---------- исходы ----------


def ev(rows):
    df = pd.DataFrame(rows, columns=["qid", "country_code", "day", "confirmed_day"])
    df["day"] = pd.to_datetime(df["day"])
    df["confirmed_day"] = pd.to_datetime(df["confirmed_day"])
    return df


def open_row(fid, b, d="2026-12-05", t0="2026-12-06"):
    return {
        "id": fid,
        "qid": "Q7",
        "b": b,
        "d": date.fromisoformat(d),
        "t0": date.fromisoformat(t0),
    }


def test_outcome_window_episode_and_presence() -> None:
    events = ev([
        (7, "FR", "2026-12-07", "2026-12-08"),   # t0 + 1 → y = 1, tau = 2
        (7, "PL", "2026-12-21", "2026-12-22"),   # t0 + 15 → вне окна
        (7, "GB", "2026-06-10", "2026-06-11"),   # прошлый эпизод
    ])  # fmt: skip
    cal = pd.date_range("2026-11-01", "2026-12-31")
    eligible = pd.DataFrame(True, index=cal, columns=list(bd.COUNTRIES))
    eligible.loc[T("2026-12-10"), "GB"] = False  # B отсутствовала в окне цели
    rows = pd.DataFrame([open_row(1, "FR"), open_row(2, "PL"), open_row(3, "GB")])
    got = {r[0]: r[1:4] for r in lc.outcomes(rows, events, eligible, date(2026, 12, 31))}
    assert got[1] == (1, 2, True)
    assert got[2] == (0, None, True)
    assert got[3] == (0, None, False)  # в оценку не пойдёт


def test_unconfirmed_event_in_b_is_not_an_outcome() -> None:
    events = ev([(7, "FR", "2026-12-07", None)])
    eligible = pd.DataFrame(
        True, index=pd.date_range("2026-11-01", "2026-12-31"), columns=list(bd.COUNTRIES)
    )
    got = lc.outcomes(pd.DataFrame([open_row(1, "FR")]), events, eligible, date(2026, 12, 31))
    assert got[0][1] == 0


# ---------- замороженная модель ----------


def test_model_mismatch_is_refused(tmp_path) -> None:
    out = tmp_path / "runs" / lc.model_ref("90")
    out.mkdir(parents=True)
    (out / "model.json").write_text(
        json.dumps({"model": {"corr_p": 0.5, "intercept": -5.0}}), encoding="utf-8"
    )
    lc.check_frozen({"coefficients": {"model": {"corr_p": 0.5, "intercept": -5.0}}}, tmp_path, "90")
    with pytest.raises(RuntimeError):
        lc.check_frozen(
            {"coefficients": {"model": {"corr_p": 0.5001, "intercept": -5.0}}}, tmp_path, "90"
        )


def test_changed_training_sample_is_refused(tmp_path) -> None:
    from p0002 import lock
    from p0002 import sample as sp

    sp.samples_dir(tmp_path).mkdir(parents=True)
    path = sp.samples_dir(tmp_path) / "theta=90_train.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(path)
    from forecast import run as rn

    lock.open_period(tmp_path, {"train_sha256": {"90": rn.sha256_file(path)}})
    lc.frozen_train(tmp_path, "90")
    pd.DataFrame({"x": [2]}).to_parquet(path)
    with pytest.raises(RuntimeError):
        lc.frozen_train(tmp_path, "90")


def test_forecast_rows_do_not_need_future_presence_of_b(tmp_path, monkeypatch) -> None:
    events = ev([(7, "DE", "2026-12-05", "2026-12-06")]).assign(views=300)
    present = pd.DataFrame(
        True, index=pd.date_range("2026-06-01", "2026-12-06"), columns=list(bd.COUNTRIES)
    )
    sizes = pd.DataFrame(5.0, index=present.index, columns=list(bd.COUNTRIES))
    monkeypatch.setattr(
        lc, "scan_previous", lambda d, th, keys, last: keys.assign(prev=float("nan"))
    )
    monkeypatch.setattr(
        win, "panel_lookup", lambda d: lambda keys: keys.assign(views=300, n_projects=1)
    )
    rows = lc.forecast_rows(
        tmp_path, 90, [date(2026, 12, 6)], date(2026, 12, 6), events, present, sizes, {}
    )
    assert set(rows["b"]) == set(bd.COUNTRIES) - {"DE"} and set(rows["t0"]) == {T("2026-12-06")}
