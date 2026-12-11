"""Реестр правил (TM-11): сверка с настоящим сводом и проверки на подложенных файлах."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_rules as cr


@pytest.fixture
def fake_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cr, "ROOT", tmp_path)
    return tmp_path


def test_registry_matches_real_claude_md() -> None:
    assert cr.check_registry_matches_claude() == []


def test_work_map_names_every_script_and_skill() -> None:
    assert cr.check_work_map() == []


def test_registry_mismatch_is_found(fake_root: Path) -> None:
    rows = "\n".join(f"| **{r.id}** | текст | откуда |" for r in cr.RULES[:-1])
    (fake_root / "CLAUDE.md").write_text(rows + "\n| **TM-99** | лишнее | — |\n", encoding="utf-8")
    texts = {f.text for f in cr.check_registry_matches_claude()}
    assert f"{cr.RULES[-1].id} есть в реестре, но не в своде CLAUDE.md" in texts
    assert "TM-99 есть в своде, но не в реестре" in texts


def test_requirement_without_reason_warns(fake_root: Path) -> None:
    (fake_root / "requirements.txt").write_text(
        "# причина\nnumpy>=2\n\nscipy>=1\nfoo>=1  # rule:TM-7 — взят временно для разведки\n",
        encoding="utf-8",
    )
    (fake_root / "requirements-dev.txt").write_text("-r requirements.txt\n", encoding="utf-8")
    found = cr.check_requirements_reasons()
    assert [f.where for f in found] == ["requirements.txt:4"]


def test_model_call_outside_entry_warns(fake_root: Path) -> None:
    (fake_root / "mod.py").write_text('URL = "https://api.deepseek.com/v1"\n', encoding="utf-8")
    (fake_root / "ok.py").write_text(
        'URL = "https://api.deepseek.com"  # rule:TM-3 — образец адреса в тесте\n',
        encoding="utf-8",
    )
    (fake_root / "tests").mkdir()
    (fake_root / "tests" / "t.py").write_text('S = "api.deepseek.com"\n', encoding="utf-8")
    assert [f.where for f in cr.check_model_calls()] == ["mod.py:1"]


def test_every_rule_names_its_guard_or_why() -> None:
    for rule in cr.RULES:
        assert rule.by or rule.why, rule.id
        assert rule.level in cr.LEVEL_MARK, rule.id


def test_block_finding_fails_run(monkeypatch: pytest.MonkeyPatch) -> None:
    finding = cr.Finding("TM-11", "x", "поломка", "починить")
    rules = (cr.Rule("TM-11", cr.BLOCK, by="тест", check=lambda: [finding]),)
    monkeypatch.setattr(cr, "RULES", rules)
    assert cr.main([]) == 1


def test_warning_fails_only_in_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    finding = cr.Finding("TM-7", "x", "без причины", "дописать")
    rules = (cr.Rule("TM-7", cr.WARN, by="тест", check=lambda: [finding]),)
    monkeypatch.setattr(cr, "RULES", rules)
    assert cr.main([]) == 0
    assert cr.main(["--strict"]) == 1


def test_measurer_without_tests_blocks(fake_root: Path) -> None:
    (fake_root / "measure").mkdir()
    (fake_root / "tests").mkdir()
    (fake_root / "measure" / "m.py").write_text(
        '@register\nclass Foo:\n    name = "foo"\n    question = "?"\n', encoding="utf-8"
    )
    (fake_root / "tests" / "test_m.py").write_text(
        "def test_foo_recovers_known():\n    pass\n", encoding="utf-8"
    )
    found = cr.check_measurer_tests()
    assert [f.text for f in found] == ["измеритель «foo» без теста на нулевых данных"]


def test_real_measurers_are_found() -> None:
    assert ("hodge", "measure/hodge.py") in cr.registered_measurers()


def test_locked_source_reader_without_check_warns(fake_root: Path) -> None:
    (fake_root / "explain").mkdir()
    (fake_root / "collect").mkdir()
    (fake_root / "explain" / "bad.py").write_text(
        'S = "wikimedia_top_per_country"\n', encoding="utf-8"
    )
    (fake_root / "explain" / "bad_a.py").write_text(
        "from lock.registry import SOURCE_A\n", encoding="utf-8"
    )
    (fake_root / "explain" / "good.py").write_text(
        'S = "wikimedia_top_per_project"\ncheck_range(d, S, a, b)\n', encoding="utf-8"
    )
    (fake_root / "collect" / "wikimedia_top.py").write_text(  # загрузчик — пишет, не считает
        'S = "wikimedia_top_per_country"\n', encoding="utf-8"
    )
    (fake_root / "collect" / "coverage.py").write_text(  # сборщик, который считает, не освобождён
        'S = "wikimedia_country_project_page"\n', encoding="utf-8"
    )
    found = sorted(f.where for f in cr.check_lock_readers())
    assert found == ["collect/coverage.py", "explain/bad.py", "explain/bad_a.py"]
