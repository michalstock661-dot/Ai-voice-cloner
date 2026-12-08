@echo off
setlocal
cd /d "%~dp0"
set PIP_NO_CACHE_DIR=1

echo Checking for Git...
where git >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git for Windows is required to install the two source projects.
    echo Download: https://git-scm.com/download/win
    pause
    exit /b 1
)

echo Checking for Python 3.10...
py -3.10 --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.10 was not found.
    echo Install 64-bit Python 3.10, then run this file again.
    echo https://www.python.org/downloads/release/python-31011/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    py -3.10 -m venv .venv
    if errorlevel 1 goto failed
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto failed

echo Installing CPU-only PyTorch for Intel Iris Xe systems...
python -m pip install torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed

echo Installing application dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo Installing OpenVoice and MeloTTS without legacy dependency pins...
python -m pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
if errorlevel 1 goto failed
python -m pip install --no-deps git+https://github.com/myshell-ai/MeloTTS.git
if errorlevel 1 goto failed

echo Downloading the pronunciation dictionary required by MeloTTS...
python -m unidic download
if errorlevel 1 (
    echo WARNING: UniDic download did not complete.
    echo You can retry inside .venv with: python -m unidic download
)

echo.
echo Installation steps completed.
echo Double-click RUN_VOICE_CLONER.bat to start the app.
pause
exit /b 0

:failed
echo.
echo INSTALLATION FAILED. Copy the error text above for troubleshooting.
pause
exit /b 1
