@echo off
setlocal
pushd "%~dp0" || exit /b 1
echo Adaptive Decision Engine V1 - offline experimental table
echo Press Enter to follow the suggestion, or Q to quit.
pluribus-adaptive-v1.exe zoom8-fit --anchor zoom8-mix-trained.nrm fast adaptive --config models/adaptive-v1.json play --hero 0 --pool 1 --tier 1 --hands 16 --trace
set "result=%errorlevel%"
popd
pause
exit /b %result%
