@echo off
setlocal
cd /d "%~dp0"
python "%~dp0experiments\zoom8-mixed-v3-search-transfer-v1\practice\launch.py" %*
if errorlevel 1 pause
