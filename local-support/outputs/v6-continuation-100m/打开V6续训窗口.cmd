@echo off
setlocal
chcp 65001 >nul
set "console=E:\eightzoom\releases\mixed-50-300bb-v6-fill\训练控制台"
cd /d "%console%"
start "" "%console%\runtime\pythonw.exe" -E -s -B -X utf8 "%~dp0v6_continue_window.py"
