@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  uv venv --python 3.10 || goto fail
)
if not exist ".venv\Lib\site-packages\mediapipe\__init__.py" (
  uv pip install -r requirements.txt || goto fail
)
if not exist "node_modules\three\build\three.module.js" (
  call npm ci || goto fail
)
.venv\Scripts\python.exe server.py
if errorlevel 1 goto fail
exit /b
:fail
echo Studio could not start. Check the messages above and README.md.
pause
exit /b 1
