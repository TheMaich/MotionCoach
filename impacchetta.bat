@echo off
rem Builds the version of Motion Coach to give to other people: a folder with "Motion Coach.exe"
rem that needs no Python and no internet, then zipped. Run it again after every change to the app.
setlocal
cd /d "%~dp0"
title Motion Coach - pacchetto da condividere
set OUT=%~dp0da condividere
set WORK=%TEMP%\motion_coach_build

if not exist ".venv\Scripts\python.exe" (
  echo  Manca l'ambiente Python. Apri prima Motion Coach con Avvia.bat, poi riprova.
  pause
  exit /b 1
)
if not exist "models\pose_landmarker_full.task" goto nomodel
if not exist "models\face_landmarker.task" goto nomodel

echo.
echo  [1/4] Controllo lo strumento che crea il pacchetto...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q pyinstaller
if errorlevel 1 goto failed

echo  [2/4] Costruisco l'app, ci vogliono un paio di minuti...
if exist "%OUT%\Motion Coach" rmdir /s /q "%OUT%\Motion Coach"
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --log-level WARN --windowed --name "Motion Coach" ^
  --icon "%~dp0icona.ico" --add-data "%~dp0models;models" --add-data "%~dp0icona.ico;." ^
  --collect-all mediapipe --exclude-module tkinter ^
  --distpath "%OUT%" --workpath "%WORK%" --specpath "%WORK%" app.py
if errorlevel 1 goto failed
rem software drawing library that this app never uses: 20 MB less
del /q "%OUT%\Motion Coach\_internal\PySide6\opengl32sw.dll" 2>nul
copy /y "Leggimi.txt" "%OUT%\Motion Coach\Leggimi.txt" >nul

echo  [3/4] Provo l'app appena costruita...
start "" /wait "%OUT%\Motion Coach\Motion Coach.exe" --verifica
if errorlevel 1 (
  echo.
  echo  L'app costruita non supera la prova. Dettagli:
  type "%OUT%\Motion Coach\verifica.txt"
  pause
  exit /b 1
)
type "%OUT%\Motion Coach\verifica.txt"
del /q "%OUT%\Motion Coach\verifica.txt" 2>nul

echo  [4/4] Creo il file zip...
if exist "%OUT%\Motion Coach.zip" del /q "%OUT%\Motion Coach.zip"
tar -a -c -f "%OUT%\Motion Coach.zip" -C "%OUT%" "Motion Coach"
if errorlevel 1 goto failed

echo.
echo  Pronto: "%OUT%\Motion Coach.zip"
echo  Manda questo file. Chi lo riceve lo estrae e apre "Motion Coach.exe".
if not "%1"=="silenzioso" pause
exit /b 0

:nomodel
echo  Mancano i modelli di tracking. Apri prima Motion Coach con Avvia.bat, poi riprova.
pause
exit /b 1

:failed
echo.
echo  Creazione del pacchetto non riuscita. Leggi i messaggi qui sopra.
pause
exit /b 1
