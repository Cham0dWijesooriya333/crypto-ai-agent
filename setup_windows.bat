@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo Crypto AI Trading Agent - Windows Setup
echo ========================================

py -3.13 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.13 was not found.
  echo Install Python 3.13 x64 and ensure the Python Launcher is installed.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating Python virtual environment...
  py -3.13 -m venv .venv
  if errorlevel 1 goto failed
)

echo Installing backend dependencies...
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed

if not exist ".env" (
  copy .env.example .env >nul
  echo Created .env. Add your Grok and OpenAI API keys to that file.
)

where node >nul 2>&1
if errorlevel 1 (
  echo.
  echo Node.js was not found. Backend setup is complete, but React needs Node.js.
  echo Install the Windows LTS installer from https://nodejs.org/en/download/
) else (
  echo Installing React dependencies...
  pushd frontend
  call npm install
  if errorlevel 1 (popd & goto failed)
  popd
)

echo.
echo Setup completed.
echo 1. Configure .env
 echo 2. Run run_windows.bat for backend
 echo 3. Run run_frontend_windows.bat for React UI
pause
exit /b 0

:failed
echo.
echo Setup failed. Copy the error above and review README.md.
pause
exit /b 1
