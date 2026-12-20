@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv-v3\Scripts\python.exe"
if not exist "%PY%" goto failed
if "%~1"=="" (
    echo Drag a folder with clean STL models onto this script.
    pause
    exit /b 1
)
if exist "runs\v3\last.pt" (
    echo Training exists. Use --resume as described in docs\meshrestore3d.md.
    pause
    exit /b 1
)
"%PY%" -u meshrestore3d.py prepare --input "%~1"
if errorlevel 1 goto failed
"%PY%" -u meshrestore3d.py train --epochs 40
if errorlevel 1 goto failed
echo Best weights in runs\v3\best.pt
pause
exit /b 0
:failed
echo Run 01_v3_demo.cmd first. For an existing cache see docs\meshrestore3d.md.
pause
exit /b 1
