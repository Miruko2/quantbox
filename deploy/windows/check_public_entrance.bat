@echo off
rem Check the read-only public paper-trading page from this PC: pages, whitelist, redirects and certificate.
rem No SSH and no password needed.
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0public_entrance.ps1" -Mode Check
if errorlevel 1 echo Some checks failed. See the message above.
pause
endlocal
