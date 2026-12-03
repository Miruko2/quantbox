@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy_quantbox_server.ps1" -Mode Rollback
if errorlevel 1 echo Rollback failed. Inspect the message above before taking action.
pause
endlocal
