@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0windows-bundle.json" (
    if not exist "%~dp0runtime\pythonw.exe" (
        echo The Windows runtime is missing. Please extract the entire ZIP again.
        pause
        exit /b 1
    )
    set "EIGHTZOOM_MIXED_ONLY=1"
    set "PYTHONHOME="
    set "PYTHONPATH="
    set "TCL_LIBRARY="
    set "TK_LIBRARY="
    set "PYTHONNOUSERSITE=1"
    start "" "%~dp0runtime\pythonw.exe" -E -s -B -X utf8 -m verification.zoom8_selfplay.resource_estimator --gui --threads 0 --buckets "%~dp0buckets"
    exit /b
)
"E:\eightzoom\outputs\eightzoom-neural-runtime\Scripts\python.exe" -X utf8 -m verification.zoom8_selfplay.resource_estimator --gui --threads 0
if errorlevel 1 pause
