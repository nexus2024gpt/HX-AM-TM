<#
.SYNOPSIS
Создаёт базу и роль журнала прогнозов на машине разработки (Postgres 17, службе postgresql-x64-17).

.DESCRIPTION
Журнал прогнозов — Postgres (концепция, «Новый репозиторий»). База отдельная от других проектов
на этом сервере: своя роль, своя база, права только на неё.

Скрипт НИЧЕГО не спрашивает: интерактивный ввод пароля выглядит как зависание. Пароль
суперпользователя берётся из PGPASSWORD или параметра; пароль роли, если не задан,
генерируется и вместе с адресом записывается в .env (DATABASE_URL). Повторный запуск
безопасен: существующие роль и база не пересоздаются, пароль существующей роли не меняется.

Кодировка UTF8: названия явлений бывают на любом языке. Локаль — первая принятая
сервером из списка (на этой машине uk-UA, как у Smart Hub): при локали C база молча
не понимает регистр нелатинских букв.

.EXAMPLE
  $env:PGPASSWORD = '<пароль postgres>'
  pwsh -File scripts\db-setup.ps1

.EXAMPLE
  pwsh -File scripts\db-setup.ps1 -Database hxam_tm_test -SkipEnvWrite
#>
[CmdletBinding()]
param(
    [string]$Database = 'hxam_tm',
    [string]$Role = 'hxam_tm',
    [string]$Superuser = 'postgres',
    [string]$SuperuserPassword,
    [string]$RolePassword,
    [string]$PgBin,
    [switch]$SkipEnvWrite
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

if (-not $PgBin) {
    $PgBin = @('D:\pgsql\bin', 'C:\Program Files\PostgreSQL\17\bin') |
        Where-Object { Test-Path (Join-Path $_ 'psql.exe') } | Select-Object -First 1
}
$psql = Join-Path ([string]$PgBin) 'psql.exe'
if (-not (Test-Path $psql)) { throw "psql не найден. Укажи путь: -PgBin 'C:\путь\к\bin'" }

if (-not $SuperuserPassword) { $SuperuserPassword = $env:PGPASSWORD }
if (-not $SuperuserPassword) {
    Write-Host "Нужен пароль суперпользователя '$Superuser': `$env:PGPASSWORD = '...' или -SuperuserPassword" -ForegroundColor Yellow
    exit 2
}

# Пароль роли: только буквы и цифры, чтобы не экранировать адрес подключения.
$explicitPassword = [bool]$RolePassword
if (-not $RolePassword) {
    $alphabet = 'abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789'
    $bytes = [byte[]]::new(24)
    [System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
    $RolePassword = -join ($bytes | ForEach-Object { $alphabet[$_ % $alphabet.Length] })
}
$sqlPw = $RolePassword.Replace("'", "''")

$env:PGPASSWORD = $SuperuserPassword
$env:PGCONNECT_TIMEOUT = '5'

function Invoke-Psql {
    param([string]$Db, [string]$Sql)
    $out = & $psql -U $Superuser -d $Db -h localhost -v ON_ERROR_STOP=1 -q -c $Sql 2>&1
    if ($LASTEXITCODE -ne 0) { throw "psql (база $Db) вернул $LASTEXITCODE`n$out" }
}

$ver = & $psql -U $Superuser -d postgres -h localhost -tAc 'SHOW server_version' 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Подключиться не удалось: проверь пароль и что служба postgresql-x64-17 запущена." -ForegroundColor Red
    exit 1
}
Write-Host "PostgreSQL $($ver.Trim())" -ForegroundColor Cyan

$roleExists = (& $psql -U $Superuser -d postgres -h localhost -tAc "SELECT 1 FROM pg_roles WHERE rolname = '$Role'") -match '1'
if (-not $roleExists) {
    Invoke-Psql -Db 'postgres' -Sql "CREATE ROLE $Role LOGIN PASSWORD '$sqlPw'"
    Write-Host "  роль '$Role' создана" -ForegroundColor Green
} elseif ($explicitPassword) {
    Invoke-Psql -Db 'postgres' -Sql "ALTER ROLE $Role PASSWORD '$sqlPw'"
    Write-Host "  роль '$Role' уже была, пароль обновлён (задан явно)" -ForegroundColor Yellow
} else {
    $SkipEnvWrite = $true
    Write-Host "  роль '$Role' уже есть — не трогаю; .env не пишу" -ForegroundColor Green
}

$exists = & $psql -U $Superuser -d postgres -h localhost -tAc "SELECT 1 FROM pg_database WHERE datname = '$Database'"
if ($exists -match '1') {
    Write-Host "  база '$Database' уже есть — пропуск" -ForegroundColor Yellow
} else {
    $created = $false
    foreach ($locale in @('uk-UA', 'en-US', 'Ukrainian_Ukraine.1251')) {
        $sql = "CREATE DATABASE $Database OWNER = $Role ENCODING = 'UTF8' " +
               "LC_COLLATE = '$locale' LC_CTYPE = '$locale' TEMPLATE = template0"
        try {
            Invoke-Psql -Db 'postgres' -Sql $sql
            Write-Host "  база '$Database' создана (UTF8, локаль $locale)" -ForegroundColor Green
            $created = $true
            break
        } catch {
            Write-Host "  локаль '$locale' не принята, пробую следующую" -ForegroundColor Yellow
        }
    }
    if (-not $created) { throw "ни одна локаль не принята: SELECT * FROM pg_collation" }
}
Invoke-Psql -Db $Database -Sql "GRANT ALL ON SCHEMA public TO $Role"

if (-not $SkipEnvWrite) {
    $envPath = Join-Path $root '.env'
    if (-not (Test-Path $envPath)) { Copy-Item (Join-Path $root '.env.example') $envPath }
    $dsn = "postgresql://${Role}:${RolePassword}@localhost:5432/$Database"
    $lines = @(Get-Content $envPath -Encoding UTF8)
    if ($lines -match '^DATABASE_URL=') { $lines = $lines -replace '^DATABASE_URL=.*', "DATABASE_URL=$dsn" }
    else { $lines += "DATABASE_URL=$dsn" }
    [IO.File]::WriteAllLines($envPath, $lines, (New-Object Text.UTF8Encoding $false))
    Write-Host "  DATABASE_URL записан в .env (пароль роли не выводится)" -ForegroundColor Green
}
Write-Host "Готово." -ForegroundColor Cyan
