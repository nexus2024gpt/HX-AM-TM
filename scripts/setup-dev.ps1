<#
Развёртывание среды разработки на машине Windows одной командой. Повторный запуск безопасен:
то, что есть, не трогается.

    pwsh -File scripts\setup-dev.ps1                 # venv, зависимости, git-хук, .env, каталог данных
    pwsh -File scripts\setup-dev.ps1 -Shortcut       # плюс ярлык VS Code на рабочем столе
    pwsh -File scripts\setup-dev.ps1 -DataDir E:\tm  # другой каталог данных

Что делает:
  1. .venv в корне проекта (Python >= 3.13; на этой машине — 3.14) и requirements-dev.txt;
  2. git config core.hooksPath .githooks — локальный сторож перед коммитом;
  3. .env из .env.example с TM_DATA_DIR (ключи не создаёт и не запрашивает);
  4. каталог данных ВНЕ репозитория: snapshots, cache, exports (всё рабочее — на D:);
  5. -Shortcut: ярлык «HX-AM TM» открывает проект в VS Code.

Чего не делает: не создаёт базу Postgres (версия и место — решение владельца, концепция,
«Решения владельца до старта»), не ставит ничего вне .venv.
#>
param(
    [string]$DataDir = "D:\HX-AM-TM-data",
    [switch]$Shortcut
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# 1. venv
$py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "[setup] создаю .venv"
    python -m venv .venv
}
$ver = & $py -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ([version]$ver -lt [version]"3.13") { throw "Нужен Python >= 3.13, в .venv $ver" }
& $py -m pip install --quiet --upgrade pip
& $py -m pip install --quiet -r requirements-dev.txt
Write-Host "[setup] .venv: Python $ver, зависимости разработки на месте"

# 2. git-хук
git config core.hooksPath .githooks
Write-Host "[setup] git core.hooksPath = .githooks"

# 3. каталог данных вне репозитория
foreach ($sub in "snapshots", "cache", "exports") {
    New-Item -ItemType Directory -Force -Path (Join-Path $DataDir $sub) | Out-Null
}
Write-Host "[setup] каталог данных: $DataDir"

# 4. .env
if (-not (Test-Path ".env")) {
    $text = Get-Content ".env.example" -Raw -Encoding UTF8
    $text = $text -replace "(?m)^TM_DATA_DIR=.*$", "TM_DATA_DIR=$DataDir"
    [IO.File]::WriteAllText((Join-Path $Root ".env"), $text, (New-Object Text.UTF8Encoding $false))
    Write-Host "[setup] создан .env (TM_DATA_DIR записан; ключи заполняются вручную)"
} else {
    Write-Host "[setup] .env уже есть — не трогаю"
}

# 5. ярлык
if ($Shortcut) {
    # VS Code: D:\Microsoft VS Code (эта машина), иначе пользовательская установка по умолчанию.
    $code = @("D:\Microsoft VS Code\Code.exe", "$env:LOCALAPPDATA\Programs\Microsoft VS Code\Code.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $code) { throw "VS Code не найден" }
    $lnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "HX-AM TM.lnk"
    $s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
    $s.TargetPath = $code
    $s.Arguments = '"' + $Root + '"'
    $s.WorkingDirectory = $Root
    $s.IconLocation = "$code,0"
    $s.Description = "HX-AM TM - миграция трендов (VS Code)"
    $s.Save()
    Write-Host "[setup] ярлык: $lnk"
}

Write-Host "[setup] готово. Дальше:"
Write-Host "        `$env:PGPASSWORD = '<пароль postgres>'; pwsh -File scripts\db-setup.ps1   # база hxam_tm"
Write-Host "        .venv\Scripts\python.exe -m scripts.check_env                              # проверка среды"
Write-Host "        .venv\Scripts\python.exe -m pytest"
