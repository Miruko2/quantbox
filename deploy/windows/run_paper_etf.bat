@echo off
rem A-share cross-asset ETF forward paper tracking (protocol paper_etf_risk_parity_v1).
rem Local, read-only public market data, hash-chained paper ledger: no orders, no broker, no keys.
rem Run after A-share market close (15:30+ CST) daily or at month-end to refresh data,
rem check QDII 513100 premium guard, and record the immutable paper snapshot.
setlocal
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (
  echo .venv not found. Run this from the QuantBox repository.
  goto :end
)
".venv\Scripts\python.exe" -m quantbox.cli etf-paper cycle --refresh --auto-init
if errorlevel 1 (
  echo ETF paper cycle failed or refused. See output above.
  goto :end
)
echo.
echo === Current ETF Paper Status ===
".venv\Scripts\python.exe" -m quantbox.cli etf-paper status
:end
pause
endlocal
