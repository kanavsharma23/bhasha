@echo off
REM Start the caption backend on Windows.
REM
REM .env is read by app/config.py itself, so there is nothing to source here -
REM unlike run.sh, which predates that and sources it in the shell.
setlocal
cd /d "%~dp0"

if not exist .env (
  echo No .env file found. Copying .env.example to .env ...
  copy .env.example .env >nul
)

if "%PORT%"=="" set PORT=8765
if "%HOST%"=="" set HOST=127.0.0.1

echo Starting BhashaCaptions backend on http://%HOST%:%PORT%
echo Health check: http://%HOST%:%PORT%/health
echo Press Ctrl+C to stop.
echo.

python -m uvicorn app.main:app --host %HOST% --port %PORT%
endlocal
