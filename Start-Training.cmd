@echo off
setlocal
cd /d "%~dp0"
"E:\eightzoom\outputs\eightzoom-neural-runtime\Scripts\python.exe" -X utf8 -m verification.zoom8_selfplay.training_progress
if errorlevel 1 pause
