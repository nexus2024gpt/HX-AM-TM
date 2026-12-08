"""Базовые уровни протокола 0001 (§9, ред. 3): константа, «число стран за первые сутки», «прошлый коридор».

Модель засчитывается, только если обыгрывает **все три** на отложенном периоде. Все три строятся только по
обучающим строкам (`split = train`) и ничего не знают о периоде проверки:

1. **Константа** — средняя частота цели за **последние 180 дней обучения** (протокол §14.5: частота
   дрейфует, средняя за весь период переносится на проверку со смещением).
2. **«Число стран за первые сутки»** — частота цели по классам числа стран-источников
   (`n_origin` = 1, 2, 3 и больше) за те же 180 дней: чем больше стран «сработало сразу», тем шире волна.
3. **«Прошлый коридор»** — частота прежних переходов A → B (`corr_p`): доля A-событий, за которыми в B
   в течение 14 дней следовало событие того же QID, по закрытым испытаниям до момента прогноза
   (для строк проверки — до конца обучения). Берётся как есть, без калибровки.

Окно «последних 180 дней» задаётся концом обучения: [train_end − 179, train_end], то есть для
`train_end = 31.12.2024` это 05.07–31.12.2024 (строки с t0 до 17.12.2024).

@invariant: функции читают только переданные обучающие строки; цель проверки сюда не попадает
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

LAST_DAYS = 180
MAX_CLASS = 3
#: Прогнозы не бывают ровно 0 или 1: иначе логарифмическая потеря бесконечна.
EPS = 1e-6


def window(train: pd.DataFrame, train_end: date, days: int = LAST_DAYS) -> pd.DataFrame:
    """Обучающие строки последних `days` дней обучения (по t0)."""
    since = pd.Timestamp(train_end - timedelta(days=days - 1))
    return train[train["t0"] >= since]


def constant_rate(train: pd.DataFrame, train_end: date) -> float:
    """Базовый уровень 1: средняя частота цели за последние 180 дней обучения."""
    recent = window(train, train_end)
    if recent.empty:
        raise ValueError("в последних 180 днях обучения нет строк")
    return float(recent["y"].mean())


def rate_by_origin(train: pd.DataFrame, train_end: date) -> dict[int, float]:
    """Базовый уровень 2: частота цели по классам числа стран-источников; редкий класс — общая частота."""
    recent = window(train, train_end)
    overall = float(recent["y"].mean())
    cls = recent["n_origin"].clip(upper=MAX_CLASS)
    table = {int(k): float(g["y"].mean()) for k, g in recent.groupby(cls)}
    return {k: table.get(k, overall) for k in range(1, MAX_CLASS + 1)}


def predict_all(rows: pd.DataFrame, train: pd.DataFrame, train_end: date) -> dict[str, np.ndarray]:
    """Прогнозы трёх базовых уровней для строк `rows`; обучение — только `train`."""
    base1 = constant_rate(train, train_end)
    table = rate_by_origin(train, train_end)
    p1 = np.full(len(rows), base1)
    p2 = rows["n_origin"].clip(upper=MAX_CLASS).map(table).to_numpy(dtype=float)
    p3 = rows["corr_p"].to_numpy(dtype=float)
    return {
        name: np.clip(p, EPS, 1 - EPS)
        for name, p in (("p_base1", p1), ("p_base2", p2), ("p_base3", p3))
    }
