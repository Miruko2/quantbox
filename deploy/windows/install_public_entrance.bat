@echo off
rem Open the read-only public paper-trading page on the server: Caddy on 80/443 for one host name, no password.
rem Double-click it in a normal window, not "Run as administrator". It asks for the sudo password once.
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0public_entrance.ps1" -Mode Install
if errorlevel 1 echo The public page was not opened. See the message above.
pause
endlocal
