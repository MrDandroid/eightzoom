@echo off
setlocal
cd /d "%~dp0"
echo 8-seat Zoom practice - SB/BB/UTG straddle 1/2/4
echo Choose seat: 0 BTN, 1 SB, 2 BB, 3 UTG, 4 UTG+1, 5 LJ, 6 HJ, 7 CO
choice /C 01234567 /N /M "Seat [0-7]: "
set /a seat=%errorlevel%-1
if %seat% LSS 0 exit /b 1
if %seat% GTR 7 exit /b 1
pluribus-audited.exe zoom8-mix play --exact-river-guard --load zoom8-mix-trained.nrm --hands 50 --seed %RANDOM% --seat %seat% --trace
pause
