@echo off
REM ===================================================================
REM Daily A-share PIT snapshot - accumulate point-in-time data for
REM survivorship-bias-free backtests.
REM
REM Triggered by Windows Task Scheduler on trading days after close.
REM The snapshot-pit command has a built-in data-quality guard: it
REM refuses to write when the data source is degraded (close all 0),
REM so weekend/holiday misfires never pollute the PIT history
REM (exit code 1, no file written).
REM
REM NOTE: keep this file ASCII-only. cmd reads .bat as the system OEM
REM codepage (GBK on zh-CN); non-ASCII comments get mis-decoded and can
REM break execution. See README_pit_snapshot.md for docs (Chinese ok there).
REM ===================================================================
if /I not "%~1"=="--enable-scheduled" (
  echo Legacy scheduled PIT task skipped. Use start_quantbox.bat.
  exit /b 0
)
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m quantbox.cli snapshot-pit >> "data\pit\_snapshot_log.txt" 2>&1
