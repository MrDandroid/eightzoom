@echo off
setlocal
cd /d "%~dp0"
set "ESTIMATOR_PY=E:\eightzoom\outputs\eightzoom-neural-runtime\Scripts\python.exe"
if not exist "%ESTIMATOR_PY%" (
  echo Existing eightzoom Python runtime was not found. Nothing was installed.
  pause
  exit /b 1
)
"%ESTIMATOR_PY%" -X utf8 -m verification.zoom8_selfplay.resource_estimator --gui --threads 0
if errorlevel 1 pause
