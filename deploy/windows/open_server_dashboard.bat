@echo off
rem Open the server dashboard read-only: an SSH tunnel (local 18321 -> server 127.0.0.1:8321),
rem then the M1 paper-trading page in the default browser. Close this window to disconnect.
rem Double-click it in a normal window, not "Run as administrator".
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0open_server_dashboard.ps1"
if errorlevel 1 echo The tunnel did not come up. See the message above.
pause
endlocal
