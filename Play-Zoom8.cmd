@echo off
setlocal
cd /d "%~dp0"
echo 8-seat Zoom offline practice - SB/BB/UTG straddle 1/2/4
echo Choose seat: 0 BTN, 1 SB, 2 BB, 3 UTG, 4 UTG+1, 5 LJ, 6 HJ, 7 CO
choice /C 01234567 /N /M "Seat [0-7]: "
set /a seat=%errorlevel%-1
if %seat% LSS 0 exit /b 1
if %seat% GTR 7 exit /b 1
echo Opponents: T tight, L loose, M mixed, P pressure, S fitted self-play
choice /C TLMPS /N /M "Opponents [T/L/M/P/S]: "
set "pick=%errorlevel%"
set "pool="
if "%pick%"=="1" set "pool=tight"
if "%pick%"=="2" set "pool=loose"
if "%pick%"=="3" set "pool=mixed"
if "%pick%"=="4" set "pool=pressure"
if "%pick%"=="5" set "pool=self-play"
if not defined pool exit /b 1
pluribus-universal.exe zoom8-fit --anchor zoom8-mix-trained.nrm practice --hero %seat% --pool "%pool%" --hands 50 --warmup-hands 1500 --seed %RANDOM% --interactive --trace
set "result=%errorlevel%"
pause
exit /b %result%
