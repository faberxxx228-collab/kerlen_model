@echo off
setlocal
chcp 65001 >nul
title Kerlen - DK Works
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Не найдено окружение Python. Проверьте папку проекта.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u -m inference.run --adapter foundation
if errorlevel 1 pause
