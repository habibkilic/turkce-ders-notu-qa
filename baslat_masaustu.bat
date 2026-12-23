@echo off
cd /d "%~dp0"
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw desktop_app.py
) else (
    python desktop_app.py
)
