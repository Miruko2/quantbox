@echo off
rem Close the read-only public paper-trading page: stops and disables Caddy on the server.
rem Double-click it in a normal window, not "Run as administrator". It asks for the sudo password once.
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0public_entrance.ps1" -Mode Disable
if errorlevel 1 echo The public page was not closed. See the message above.
pause
endlocal
