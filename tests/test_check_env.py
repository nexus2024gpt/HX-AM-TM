"""Доктор среды и хук: значения переменных не попадают в вывод, пути вне проекта не линтятся."""

from __future__ import annotations

from scripts import check_env, guard


def test_check_keys_never_prints_values() -> None:
    secret = "значение-которое-нельзя-печатать"
    lines = check_env.check_keys({"DEEPSEEK_API_KEY": secret, "WIKIMEDIA_USER_AGENT": secret})
    assert all(secret not in line for line in lines)
    assert any("DEEPSEEK_API_KEY: задан" in line for line in lines)
    assert any("YOUTUBE_API_KEY: не задан" in line for line in lines)


def test_missing_data_dir_and_db_are_blocking() -> None:
    assert check_env.check_data_dir({})[0].startswith("✗")
    assert check_env.check_db({})[0].startswith("✗")


def test_guard_post_ignores_files_outside_project(tmp_path) -> None:
    outside = tmp_path / "scratch.py"
    outside.write_text("print('x')\n", encoding="utf-8")
    assert guard.post({"tool_input": {"file_path": str(outside)}}) == 0
