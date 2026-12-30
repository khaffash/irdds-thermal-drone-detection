@echo off
rem Starts the drone monitor. Double-click this file. The guide is interface\README.md.
cd /d "%~dp0"
title IRDDS Monitor
set PYTHON=.venv\Scripts\python.exe

if not exist %PYTHON% (
  echo There is no Python environment .venv in this folder yet.
  echo Set it up first: see "Set up once" in interface\README.md.
  pause
  exit /b 1
)

%PYTHON% -c "import fastapi, uvicorn, websockets" 2>nul
if errorlevel 1 (
  echo First start: three packages for the page are missing: fastapi, uvicorn and websockets.
  echo pip now downloads them and the small packages they need into the folder .venv, about 4 MB together.
  echo This needs the internet once.
  pause
  %PYTHON% -m pip install -r requirements-interface.txt
  if errorlevel 1 (
    echo The packages could not be installed. Check the internet connection and start this file again.
    pause
    exit /b 1
  )
)

%PYTHON% interface\app.py %*
if errorlevel 1 pause
