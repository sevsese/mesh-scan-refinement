@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv-v3\Scripts\python.exe"
if exist "%PY%" goto setup
py -3.12 -m venv .venv-v3
if errorlevel 1 goto failed
:setup
"%PY%" -m pip install -r requirements-v3.txt
if errorlevel 1 goto failed
"%PY%" -c "import torch; print('PyTorch', torch.__version__, 'CUDA', torch.cuda.is_available())"
if errorlevel 1 goto failed
"%PY%" -u meshrestore3d.py quickstart --show
if errorlevel 1 goto failed
echo Demo complete. See results\mesh3d.
pause
exit /b 0
:failed
echo Check Python 3.12 and the error above. See docs\meshrestore3d.md.
pause
exit /b 1
