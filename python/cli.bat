@echo off
REM Command-line mode (no panel). Examples:
REM   cli.bat --list-windows
REM   cli.bat --window "VLC" --fps-limit 60
REM   cli.bat --monitor 1 --fullscreen --half
REM   cli.bat --source 0 --vcam --no-window
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python sbs3d.py %*
