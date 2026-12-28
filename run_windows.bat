@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. Run setup_windows.bat first.
  pause
  exit /b 1
)
if not exist ".env" (
  echo .env file missing. Copy .env.example to .env and configure it.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
