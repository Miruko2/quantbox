@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1

if not exist ".venv\Scripts\python.exe" (
  echo QuantBox Python environment not found.
  pause
  exit /b 1
)
if not exist "okx_demo_config.json" (
  echo OKX Demo config not found: okx_demo_config.json
  pause
  exit /b 1
)

echo Starting OKX Demo: BTC/USDT, 1h, isolated 5x.
echo Keep this window open. Ctrl+C stops monitoring but does not close a position.
".venv\Scripts\python.exe" -m quantbox.cli perp-demo --symbols "BTC/USDT" --timeframe 1h --leverage 5

echo.
echo Demo monitor stopped. Check OKX Demo positions before closing this window.
pause
endlocal
