@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Please run INSTALL_CPU_WINDOWS.bat first.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python app.py
pause
