@echo off
REM Opens the sbs3d control panel.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" pythonw panel.py
