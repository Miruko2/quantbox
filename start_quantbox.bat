@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo QuantBox Python environment not found: .venv\Scripts\python.exe
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -m quantbox.launcher
if errorlevel 1 (
  echo QuantBox startup failed. Check logs\dashboard.log
  pause
  exit /b 1
)

endlocal
