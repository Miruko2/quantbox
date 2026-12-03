@echo off
REM ===================================================================
REM Daily A-share event archive - accumulate backfillable event history.
REM Complements daily_pit_snapshot.bat (PIT = tradable pool; this = events).
REM
REM Writes only under <repo>\data\events\
REM (TEMP/TMP pinned to data\_tmp by the CLI). Never writes to C:.
REM
REM Keep this file ASCII-only (cmd OEM/GBK).
REM ===================================================================
if /I not "%~1"=="--enable-scheduled" (
  echo Legacy scheduled event task skipped. Use start_quantbox.bat.
  exit /b 0
)
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m quantbox.cli snapshot-events >> "data\events\_snapshot_log.txt" 2>&1
