@echo off
setlocal
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" exit /b 0
".venv\Scripts\python.exe" "%~dp0igx_cursor_stop_dispatch.py" %*