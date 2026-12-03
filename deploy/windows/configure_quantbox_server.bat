@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0configure_quantbox_server.ps1"
if errorlevel 1 echo Configuration failed.
pause
endlocal
