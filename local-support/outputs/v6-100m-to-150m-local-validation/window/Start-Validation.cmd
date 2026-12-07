@echo off
setlocal
chcp 65001 >nul
set "PYTHONHOME="
set "PYTHONPATH="
set "TCL_LIBRARY="
set "TK_LIBRARY="
cd /d "%~dp0"
start "" "E:\eightzoom\outputs\eightzoom-neural-runtime\Scripts\pythonw.exe" -E -s -B -X utf8 "%~dp0start.py"

