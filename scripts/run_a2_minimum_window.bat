@echo off
setlocal
cd /d "%~dp0.."

echo ============================================================
echo  QuantBox A2 minimum-window diagnostic
echo  Resumes the existing atomic refresh manifest.
echo  It will not start A2 until refresh failures are cleared.
echo ============================================================
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_a2_minimum_window.ps1"
set RC=%ERRORLEVEL%

echo.
echo Exit code: %RC%
echo   0 = A2 data gates passed and evidence verified
echo   2 = honest data-gate block or refresh incomplete
echo   3 = evidence fail-closed
echo.
echo See logs\run_a2_minimum_window-*.log for the complete output.
pause
exit /b %RC%
