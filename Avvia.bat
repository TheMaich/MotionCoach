@echo off
rem Starts Motion Coach. If something is missing (first start on a new PC or folder), sets it up first.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto setup
if not exist ".venv\Lib\site-packages\mediapipe" goto setup
if not exist ".venv\Lib\site-packages\PySide6" goto setup
if not exist ".venv\Lib\site-packages\cv2" goto setup
if not exist "models\pose_landmarker_full.task" goto setup
if not exist "models\face_landmarker.task" goto setup
start "" ".venv\Scripts\pythonw.exe" app.py
exit /b 0

:setup
start "Motion Coach - setup" cmd /c ""%~dp0installa.bat" avvia"
exit /b 0
