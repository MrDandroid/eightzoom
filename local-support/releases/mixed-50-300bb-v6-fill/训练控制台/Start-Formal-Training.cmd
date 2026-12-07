@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0windows-bundle.json" (
    if not exist "%~dp0runtime\pythonw.exe" (
        echo Extract the entire Windows training bundle first.
        pause
        exit /b 1
    )
    set "PYTHONHOME="
    set "PYTHONPATH="
    set "TCL_LIBRARY="
    set "TK_LIBRARY="
    start "" "%~dp0runtime\pythonw.exe" -E -s -B -X utf8 -m verification.zoom8_selfplay.formal_campaign
    exit /b
)
"E:\eightzoom\outputs\eightzoom-neural-runtime\Scripts\python.exe" -X utf8 -m verification.zoom8_selfplay.formal_campaign
if errorlevel 1 pause
