@echo off
setlocal
cd /d "%~dp0"

REM ============================================================
REM  Three-tier local test cadence (measured 2026-08-20).
REM
REM    run_tests.bat <path...>   focused   ~8s   the file(s) you just touched
REM    run_tests.bat fast        parallel  ~58s  whole suite, 10 workers
REM    run_tests.bat full        serial    ~240s whole suite, authoritative
REM
REM  Why "full" stays serial even though "fast" exists: parallel runs hide
REM  ordering and shared-state problems (resident collectors, atomic writes,
REM  tests sharing reports/ and data/_tmp), and serial is the baseline the
REM  historical pass counts were measured with. Use fast while iterating,
REM  full before wrapping up or committing.
REM
REM  --basetemp must stay inside the repo: %TEMP% has produced WinError 5
REM  (access denied) on this machine, which turns every tmp_path test into
REM  an ERROR rather than a failure. See pytest.ini.
REM
REM  Note: the deploy gate (deploy/linux/quantbox-release) does NOT run the
REM  whole suite - only 5 unit/deploy files. "full" is a self-imposed bar.
REM ============================================================

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found next to this file.
  exit /b 1
)

set PY=.venv\Scripts\python.exe
set BASETEMP=--basetemp=_ptmp_run

if "%~1"=="" goto :usage
if /i "%~1"=="fast" goto :fast
if /i "%~1"=="full" goto :full
goto :focused

:fast
echo === fast: whole suite, 10 workers ===
"%PY%" -m pytest tests -q -n 10 --dist loadfile %BASETEMP%
goto :done

:full
echo === full: whole suite, serial (authoritative) ===
"%PY%" -m pytest tests -q %BASETEMP%
goto :done

:focused
echo === focused: %* ===
"%PY%" -m pytest %* -q %BASETEMP%
goto :done

:usage
echo Usage:
echo   run_tests.bat tests\test_foo.py [tests\test_bar.py ...]   focused
echo   run_tests.bat fast                                        parallel suite
echo   run_tests.bat full                                        serial suite
exit /b 1

:done
set RC=%ERRORLEVEL%
if exist "_ptmp_run" rmdir /s /q "_ptmp_run"
echo.
echo Exit code: %RC%
if not "%RC%"=="0" echo   ^(re-run just the failures with: %PY% -m pytest tests --lf -q %BASETEMP%^)
exit /b %RC%
