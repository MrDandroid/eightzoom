@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Stop-Zoom8-Quality.ps1" %*
if errorlevel 1 pause
