@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" uv venv --python 3.10
if not exist ".venv\Lib\site-packages\scipy" uv pip install -r requirements.txt
if not exist "node_modules\three" call npm ci
.venv\Scripts\python server.py
if errorlevel 1 pause
