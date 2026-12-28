@echo off
setlocal
cd /d "%~dp0frontend"
where node >nul 2>&1
if errorlevel 1 (
  echo Node.js is not installed or not available in PATH.
  pause
  exit /b 1
)
if not exist "node_modules" call npm install
if errorlevel 1 goto failed
call npm run build
if errorlevel 1 goto failed
 echo.
 echo React build created in frontend\dist.
 echo Restart run_windows.bat and open http://127.0.0.1:8000
pause
exit /b 0
:failed
echo Frontend build failed. Check the errors above.
pause
exit /b 1
