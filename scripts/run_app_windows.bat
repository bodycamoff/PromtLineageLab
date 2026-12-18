@echo off
setlocal
cd /d "%~dp0.."
if not defined PROMPTLAB_HOST set "PROMPTLAB_HOST=127.0.0.1"
if not defined PROMPTLAB_PORT set "PROMPTLAB_PORT=8000"
set "LITELLM_LOCAL_MODEL_COST_MAP=True"
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
echo Datasets: http://%PROMPTLAB_HOST%:%PROMPTLAB_PORT%/datasets
echo Press Ctrl+C to stop.
"%PYTHON%" -m uvicorn app.main:app --host "%PROMPTLAB_HOST%" --port "%PROMPTLAB_PORT%"
if errorlevel 1 pause
