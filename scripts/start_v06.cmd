@echo off
if not defined VIRTUAL_ENV (
  echo Activate .venv first: .venv\Scripts\activate.bat
  exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_v06.ps1"
