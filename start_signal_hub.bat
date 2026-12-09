@echo off
cd /d "%~dp0"
echo Starting Zero-Cost US Treasury Futures Signal Hub on http://127.0.0.1:8765 ...
".venv\Scripts\python.exe" "signal_dashboard.py"
pause
