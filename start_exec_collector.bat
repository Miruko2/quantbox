@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo QuantBox Python environment not found: .venv\Scripts\python.exe
  pause
  exit /b 1
)

echo QuantBox public execution collector: BTC/USDT and ETH/USDT
echo This window must remain open. Press Ctrl+C to stop safely.
echo No API key, account endpoint, Demo, or order entry is used.
echo Run "perp-data exec-update" once beforehand to initialize historical tracks.
echo.

".venv\Scripts\python.exe" -m quantbox.cli perp-data exec-watch --symbols "BTC/USDT,ETH/USDT"
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo Collector stopped with exit code %EXIT_CODE%.
  pause
)
exit /b %EXIT_CODE%
