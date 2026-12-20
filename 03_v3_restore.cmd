@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv-v3\Scripts\python.exe"
if not exist "%PY%" goto failed
if "%~1"=="" (
    echo Drag an STL or a folder with scans onto this script.
    pause
    exit /b 1
)
set "WEIGHTS=runs\v3\best.pt"
if exist "%WEIGHTS%" goto restore
echo No trained weights found. This is a DEMO on procedural weights only.
set "WEIGHTS=weights\mesh3d_demo_only.pt"
:restore
set "OUT=results\mesh3d\run_%RANDOM%_%RANDOM%"
if exist "%OUT%" goto restore
"%PY%" -u restore_stl.py --model v3 --weights "%WEIGHTS%" --input "%~1" --output "%OUT%"
if errorlevel 1 goto failed
echo Output in %OUT%
start "" "%OUT%"
pause
exit /b 0
:failed
echo Check the error above. Run 01_v3_demo.cmd first. See docs\meshrestore3d.md.
pause
exit /b 1
