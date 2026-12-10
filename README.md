# HX-AM-TM — миграция трендов

Метод и инструмент: где, когда и с какой вероятностью явление перейдёт из одной страны в другую,
с проверкой прогнозов открытым журналом сбывшихся и несбывшихся.

- Концепция: пока не в репозитории (решается отдельно)
- Конвейер по шагам: [docs/PIPELINE.md](docs/PIPELINE.md)
- Правила проекта: [CLAUDE.md](CLAUDE.md); как идёт работа — [docs/RABOTA.md](docs/RABOTA.md); отложенное — [BACKLOG.md](BACKLOG.md)
- Карта модулей (собирается из докстрингов): [docs/ARCHMAP.md](docs/ARCHMAP.md)
- Решения (ADR): [DECISIONS/](DECISIONS/)

Статус: этап 0 — протокол. Кода метода ещё нет; есть среда разработки и каркас.

## Развернуть среду (Windows)

Нужны Python 3.13+, Git, PowerShell 7, VS Code.

```powershell
git clone https://github.com/nexus2024gpt/HX-AM-TM.git
cd HX-AM-TM
pwsh -File scripts\setup-dev.ps1 -Shortcut   # .venv, зависимости, git-хук, .env, каталог данных, ярлык
.venv\Scripts\python.exe -m pytest
```

Данные площадок лежат вне репозитория (`TM_DATA_DIR` в `.env`) и в git не попадают.

## Проверки

Локально — `pre-commit` (`.githooks/`), в репозитории — GitHub Actions:
`CI` (линт, карта модулей, данные в индексе, тесты) и `Секреты` (gitleaks по всей истории).

## Лицензия

Apache 2.0, см. [LICENSE](LICENSE).
