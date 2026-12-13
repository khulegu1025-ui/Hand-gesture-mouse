@echo off
rem LIVE: your hand controls the real mouse.  F8 = pause/resume, F9 = quit.
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
%PY% run_controller.py %*
pause
