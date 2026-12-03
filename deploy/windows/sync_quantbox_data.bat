@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0sync_quantbox_data.ps1"
set "code=%ERRORLEVEL%"
if not "%code%"=="0" (
  echo.
  echo Quantbox public-data sync failed. Last-good local snapshot was not changed.
) else (
  echo.
  echo Quantbox public-data sync completed.
)
pause
exit /b %code%
