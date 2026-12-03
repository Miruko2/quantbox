@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy_quantbox_server.ps1" -Mode Status
if errorlevel 1 echo Status check failed. Inspect the message above.
pause
endlocal
