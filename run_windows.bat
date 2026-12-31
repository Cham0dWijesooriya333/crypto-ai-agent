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
.venv\Scripts\python.exe -m app.server
pause
