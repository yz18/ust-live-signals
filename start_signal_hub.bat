@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Stopping any previous Signal Hub instance on port 8765...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*signal_dashboard.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
timeout /t 1 /nobreak >nul
echo Starting Zero-Cost US Treasury Futures Signal Hub on http://127.0.0.1:8765 ...
".venv\Scripts\python.exe" "signal_dashboard.py"
pause
