@echo off
cd /d "%~dp0.."
if exist "D:\conda\pythonw.exe" (
  start "" "D:\conda\pythonw.exe" "desktop\terminal.py"
) else (
  python desktop\terminal.py
  if errorlevel 1 pause
)
