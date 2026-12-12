@echo off
setlocal
cd /d "%~dp0"
title JMForecasting - Launcher

echo JMForecasting - starting application
echo [1/5] Checking required files
echo Checking app.py
if not exist "app.py" goto missing
echo Checking requirements.txt
if not exist "requirements.txt" goto missing
echo Checking python.exe
if not exist ".venv\Scripts\python.exe" goto setup
set "PYTHON=.venv\Scripts\python.exe"
goto libraries

:setup
echo [2/5] Checking Python installation...
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
if not errorlevel 1 (
    set "COMMAND=py -3"
    goto create
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
if not errorlevel 1 (
    set "COMMAND=python"
    goto create
)
echo Python 3.10 or newer is required.
echo Opening the official Python download page...
start "" "https://www.python.org/downloads/windows/"
echo Install Python and run START.bat again.
goto failed

:create
echo [3/5] Creating virtual environment...
echo Creating venv
%COMMAND% -m venv .venv
if errorlevel 1 goto failed
echo Setting python
set "PYTHON=.venv\Scripts\python.exe"

:libraries
echo [4/5] Checking/downloading required libraries...
"%PYTHON%" -c "import streamlit,numpy,pandas,statsmodels,sklearn,xgboost,yfinance" >nul 2>nul
if errorlevel 1 (
    echo Installing missing libraries. Internet connection required...
    "%PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)

echo [5/5] Starting JMForecasting. Keep this window open.
"%PYTHON%" -m streamlit run app.py --server.headless=false --browser.gatherUsageStats=false
if errorlevel 1 goto failed
exit /b 0

:missing
echo Missing project files. Extract the complete ZIP first.
:failed
echo.
echo JMForecasting could not start. See the message above.
pause
exit /b 1
