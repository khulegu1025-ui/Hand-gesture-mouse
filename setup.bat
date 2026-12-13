@echo off
rem One-time setup: private Python environment (.venv), packages, hand tracking model.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv || python -m venv .venv
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" download_model.py
echo.
echo Setup finished. Next: double-click 1_record_gestures.bat
pause
