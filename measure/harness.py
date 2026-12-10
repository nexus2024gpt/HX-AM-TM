"""Стенд измерителей: измеритель регистрируется, только если у него есть тесты на синтетике и на нуле (ADR-0007 П1).

Измеритель — отдельный инструмент, отвечающий ровно на один вопрос: берёт таблицу или массив, выдаёт одно
число с интервалом (`Estimate`). Выход одного измерителя не идёт на вход другому, кроме как через
записанную таблицу.

Регистрация — декоратор `@register` над классом с полями `name`, `question`, `null_model`. Условие
применимости держит машина: `python -m scripts.check_rules` (TM-9) находит каждый `@register` в
`measure/` и требует в `tests/` два теста с именами `test_<name>_recovers_known` (на синтетических данных
с известным ответом измеритель восстанавливает его) и `test_<name>_null` (на данных без структуры —
ответ нулевой модели). Без них прогон красный.

@invariant: `get` отдаёт только зарегистрированный измеритель
"""

from __future__ import annotations

import contextlib
import importlib
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Estimate:
    """Число измерителя с интервалом; `null` — значение нулевой модели, с которым его сравнивают."""

    value: float
    ci_low: float
    ci_high: float
    null: float | None = None


class Measurer(Protocol):
    name: str
    question: str
    null_model: str

    def measure(self, data: Any) -> Estimate: ...


REGISTRY: dict[str, type] = {}


def register[T](cls: type[T]) -> type[T]:
    """Зарегистрировать измеритель; поля `name`, `question`, `null_model` обязательны."""
    for field in ("name", "question", "null_model"):
        if not str(getattr(cls, field, "")).strip():
            raise TypeError(f"{cls.__name__}: у измерителя нет поля {field}")
    name = cls.name  # type: ignore[attr-defined]
    if name in REGISTRY and REGISTRY[name] is not cls:
        raise ValueError(f"измеритель «{name}» уже зарегистрирован")
    REGISTRY[name] = cls
    return cls


def get(name: str) -> Measurer:
    """Экземпляр зарегистрированного измерителя."""
    if name not in REGISTRY:
        # измеритель живёт в модуле measure/<name>.py и регистрируется при импорте
        with contextlib.suppress(ModuleNotFoundError):
            importlib.import_module(f"measure.{name}")
    if name not in REGISTRY:
        raise KeyError(f"измерителя «{name}» нет в реестре: {sorted(REGISTRY)}")
    return REGISTRY[name]()
