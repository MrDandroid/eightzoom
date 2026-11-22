@echo off
setlocal
pushd "%~dp0" || exit /b 1
echo eightzoom Fast Strategy V1 - isolated offline trial
echo Press Enter to follow the suggested action, or Q to quit.
pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm fast play --load models/zoom8-fast-v1-r3.nrf --student b --hands 32 --seat 0 --pool 5 --seed %RANDOM% --trace
set "result=%errorlevel%"
popd
pause
exit /b %result%
