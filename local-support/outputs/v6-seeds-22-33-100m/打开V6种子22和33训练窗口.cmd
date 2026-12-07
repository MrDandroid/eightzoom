@echo off
setlocal
chcp 65001 >nul
set "console=E:\eightzoom\releases\mixed-50-300bb-v6-fill\训练控制台"
set "PYTHONHOME="
set "PYTHONPATH="
set "TCL_LIBRARY="
set "TK_LIBRARY="
cd /d "%console%"
start "" "%console%\runtime\pythonw.exe" -E -s -B -X utf8 "%~dp0v6_two_seed_window.py"
