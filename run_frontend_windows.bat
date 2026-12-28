@echo off
setlocal
cd /d "%~dp0frontend"
where node >nul 2>&1
if errorlevel 1 (
  echo Node.js is not installed or not available in PATH.
  echo Install the current Windows LTS installer from https://nodejs.org/en/download/
  pause
  exit /b 1
)
if not exist "node_modules" (
  echo Installing React dependencies...
  call npm install
  if errorlevel 1 goto failed
)
call npm run dev
exit /b 0
:failed
echo Frontend dependency installation failed.
pause
exit /b 1
