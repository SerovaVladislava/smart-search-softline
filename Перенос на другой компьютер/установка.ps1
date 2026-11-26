# Установка «Умного поиска» на новом компьютере (Windows).
# Запуск из корня проекта:
#   powershell -ExecutionPolicy Bypass -File ".\Перенос на другой компьютер\установка.ps1"
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
Write-Host "Папка проекта: $root"

# 1. Python 3.10+
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Не найден Python. Установите Python 3.10+ с python.org (галочка 'Add python.exe to PATH')."
}
& python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Нужен Python 3.10 или новее. Сейчас: $(python --version)" }

# 2. Виртуальное окружение и библиотеки
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Создаю виртуальное окружение .venv ..."
    & python -m venv .venv
}
$py = Join-Path $root ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Не удалось установить библиотеки (см. сообщения выше)." }

# 3. Большие файлы: сначала Git LFS, затем докачка того, чего не хватает
if ((Get-Command git -ErrorAction SilentlyContinue) -and (Test-Path ".git")) {
    Write-Host "Получаю большие файлы через Git LFS ..."
    & git lfs pull
}
$env:PYTHONIOENCODING = "utf-8"
& $py scripts\download_data.py
if ($LASTEXITCODE -ne 0) { throw "Не удалось скачать данные или модель." }

# 4. Поисковый индекс и проверка качества (если векторов нет, нейросеть посчитает их — до ~12 минут)
& $py scripts\build_index.py
if ($LASTEXITCODE -ne 0) { throw "Не удалось построить индекс." }
& $py scripts\evaluate.py

Write-Host ""
Write-Host "Готово. Запуск: двойной щелчок по 'Перенос на другой компьютер\запуск.bat'"
Write-Host "или команда: .\.venv\Scripts\python.exe run.py   ->   http://127.0.0.1:8010"
