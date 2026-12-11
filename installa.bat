@echo off
rem Sets up what Motion Coach needs: Python packages and the tracking models.
setlocal
cd /d "%~dp0"
title Motion Coach - setup
echo.
echo  Setting up Motion Coach. Only the first time: a few minutes and an internet connection.
echo.

if exist ".venv\Scripts\python.exe" goto packages
echo  [1/3] Creating the Python environment...
where py >nul 2>nul
if %errorlevel%==0 (py -3 -m venv .venv) else (python -m venv .venv)
if not exist ".venv\Scripts\python.exe" (
  echo.
  echo  Python not found. Install it from https://www.python.org/downloads/ and open Motion Coach again.
  pause
  exit /b 1
)

:packages
echo  [2/3] Installing the packages...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo.
  echo  Installing the packages failed. Check the connection and try again.
  pause
  exit /b 1
)

echo  [3/3] Checking the tracking models...
if not exist models mkdir models
set BASE=https://storage.googleapis.com/mediapipe-models
if not exist "models\pose_landmarker_full.task" curl -L --fail -o "models\pose_landmarker_full.task" "%BASE%/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
if not exist "models\face_landmarker.task" curl -L --fail -o "models\face_landmarker.task" "%BASE%/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
if not exist "models\pose_landmarker_full.task" goto nomodel
if not exist "models\face_landmarker.task" goto nomodel
rem the precise model (about 30 MB): better on hands and wrists, slower. Optional: the app works without it
if not exist "models\pose_landmarker_heavy.task" curl -L --fail -o "models\pose_landmarker_heavy.task" "%BASE%/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"

echo.
echo  Ready.
if "%1"=="avvia" start "" ".venv\Scripts\pythonw.exe" app.py
exit /b 0

:nomodel
echo.
echo  Could not download the models. Check the connection and try again.
pause
exit /b 1
