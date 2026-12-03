@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy_quantbox_server.ps1" -Mode Deploy
if errorlevel 1 echo Deployment failed; the server keeps or restores the previous release.
pause
endlocal
