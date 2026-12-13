@echo off
rem Safe test: shows recognised gestures, but the real mouse does not move or click.
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
%PY% run_controller.py --dry-run %*
pause
