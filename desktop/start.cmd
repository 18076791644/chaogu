@echo off
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
set "PY=python"
if exist "D:\conda\python.exe" set "PY=D:\conda\python.exe"
"%PY%" desktop\unified.py
if errorlevel 1 pause
