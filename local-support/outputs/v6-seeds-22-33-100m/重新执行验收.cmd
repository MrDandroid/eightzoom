@echo off
setlocal
chcp 65001 >nul
"E:\eightzoom\outputs\eightzoom-neural-runtime\Scripts\python.exe" -X utf8 "%~dp0evaluation\evaluate_seeds.py" --run-root "%~dp0training"
if errorlevel 1 pause
