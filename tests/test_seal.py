"""Печати на данные (TM-8): границы включительно, открытие один раз и только с протоколом, резерв — никогда."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from seal import registry as sr

RECORD = {"protocol": "0005r1", "accepted": "владелец 01.01.2027: «принимаю»", "commit": "abc1234"}


@pytest.mark.parametrize("day", [date(2021, 1, 1), date(2022, 6, 1), date(2022, 12, 31)])
def test_sealed_days_refused_until_opened(tmp_path: Path, day: date) -> None:
    with pytest.raises(sr.SealedData):
        sr.check_read(tmp_path, sr.SOURCE_B, day)
    with pytest.raises(sr.SealedData):
        sr.check_read(tmp_path, sr.SOURCE_C, day)


@pytest.mark.parametrize("day", [date(2020, 12, 31), date(2023, 1, 1), date(2024, 6, 1)])
def test_days_outside_seal_are_free(tmp_path: Path, day: date) -> None:
    sr.check_read(tmp_path, sr.SOURCE_B, day)


def test_source_a_is_not_under_bc_seal(tmp_path: Path) -> None:
    sr.check_read(tmp_path, sr.SOURCE_A, date(2022, 6, 1))


def test_range_touching_seal_is_refused(tmp_path: Path) -> None:
    with pytest.raises(sr.SealedData):
        sr.check_range(tmp_path, sr.SOURCE_B, date(2022, 12, 1), date(2023, 3, 1))
    sr.check_range(tmp_path, sr.SOURCE_B, date(2023, 1, 1), date(2025, 1, 8))


def test_open_once_with_protocol(tmp_path: Path) -> None:
    sr.open_seal(tmp_path, "bc-2021-2022", RECORD)
    sr.check_read(tmp_path, sr.SOURCE_B, date(2022, 6, 1))
    with pytest.raises(sr.SealAlreadyOpened):
        sr.open_seal(tmp_path, "bc-2021-2022", RECORD)


@pytest.mark.parametrize("key", ["protocol", "accepted", "commit"])
def test_open_without_protocol_refused(tmp_path: Path, key: str) -> None:
    with pytest.raises(ValueError):
        sr.open_seal(tmp_path, "bc-2021-2022", {**RECORD, key: ""})
    assert not sr.is_open(tmp_path, sr.get("bc-2021-2022"))


@pytest.mark.parametrize("source", [sr.SOURCE_A, sr.SOURCE_B, sr.SOURCE_C, sr.SOURCE_GTA])
def test_reserve_never_opens(tmp_path: Path, source: str) -> None:
    with pytest.raises(sr.SealedData):
        sr.open_seal(tmp_path, "reserve-2026", RECORD)
    for day in (date(2026, 1, 1), date(2026, 5, 31)):
        with pytest.raises(sr.SealedData):
            sr.check_read(tmp_path, source, day)
    if source in (
        sr.SOURCE_A,
        sr.SOURCE_GTA,
    ):  # A с 01.06.2026 — живой журнал; B и C — под bc-2026-06
        sr.check_read(tmp_path, source, date(2026, 6, 1))


@pytest.mark.parametrize("source", [sr.SOURCE_B, sr.SOURCE_C])
@pytest.mark.parametrize("day", [date(2026, 6, 1), date(2026, 12, 10), date(2030, 1, 1)])
def test_bc_from_june_2026_sealed_including_future(tmp_path: Path, source: str, day: date) -> None:
    with pytest.raises(sr.SealedData):
        sr.check_read(tmp_path, source, day)


def test_bc_june_2026_opens_separately(tmp_path: Path) -> None:
    sr.open_seal(tmp_path, "bc-2026-06", RECORD)
    sr.check_read(tmp_path, sr.SOURCE_B, date(2026, 9, 1))
    with pytest.raises(sr.SealedData):  # набор 2021–2022 остаётся закрытым
        sr.check_read(tmp_path, sr.SOURCE_B, date(2022, 6, 1))
    sr.check_read(tmp_path, sr.SOURCE_A, date(2026, 9, 1))
    sr.check_range(
        tmp_path, sr.SOURCE_B, date(2023, 1, 1), date(2025, 12, 31)
    )  # между наборами — свободно
