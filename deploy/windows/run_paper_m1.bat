@echo off
rem M1 paper forward test (protocol paper_m1_v1).
rem Once the paper ledger has been handed to the server (v2-paper export-seed writes
rem reports\v2_paper_ledger.jsonl.migrated.json), the server's quantbox-paper-trading timer
rem is the only writer and this file only shows the local status. Results are on the
rem dashboard page http://127.0.0.1:8321/#paper (over the SSH tunnel).
rem Before the hand-over it behaves as before: update public data, then one logged read.
rem Local and zero-risk: no orders, no API keys, no account. Before the hand-over, run it
rem about weekly (at least every 60 days, or OKX's funding history no longer reaches the
rem stored rows).
setlocal
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (
  echo .venv not found. Run this from the QuantBox repository.
  goto :end
)
if exist "reports\v2_paper_ledger.jsonl.migrated.json" (
  echo The paper ledger now lives on the server; showing the local status only.
  ".venv\Scripts\python.exe" -m quantbox.cli v2-paper status
  goto :end
)
".venv\Scripts\python.exe" -m quantbox.cli v2-paper update-data
if errorlevel 1 (
  echo Data update incomplete; no read was made. See the output above.
  goto :end
)
".venv\Scripts\python.exe" -m quantbox.cli v2-paper read --confirm
if errorlevel 1 echo The read was refused or failed; see the output above.
:end
pause
endlocal
