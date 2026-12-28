@echo off
setlocal
cd /d "%~dp0"
start "Crypto AI Backend" "%ComSpec%" /k "cd /d ""%~dp0"" && run_windows.bat"
start "Crypto AI React Frontend" "%ComSpec%" /k "cd /d ""%~dp0"" && run_frontend_windows.bat"
echo Backend: http://127.0.0.1:8000
echo React UI: http://127.0.0.1:5173
