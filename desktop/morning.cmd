@echo off
cd /d "%~dp0.."
set "PY=python"
if exist "D:\conda\python.exe" set "PY=D:\conda\python.exe"
"%PY%" scripts\pulse_watch.py %*
pause
