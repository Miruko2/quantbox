@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy_quantbox_server.ps1" -Mode Initialize
if errorlevel 1 echo Initialization failed. See the message above.
pause
endlocal
