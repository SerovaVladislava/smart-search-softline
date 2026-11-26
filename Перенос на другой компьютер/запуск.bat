@echo off
chcp 65001 >nul
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Сначала выполните установку: powershell -ExecutionPolicy Bypass -File ".\Перенос на другой компьютер\установка.ps1"
  pause
  exit /b 1
)
echo Запускаю умный поиск. Браузер откроется через 15 секунд: http://127.0.0.1:8010
echo Чтобы остановить сервер, закройте это окно.
start "" /min cmd /c "timeout /t 15 >nul & start http://127.0.0.1:8010"
".venv\Scripts\python.exe" run.py
pause
