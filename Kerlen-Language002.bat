@echo off
setlocal
chcp 65001 >nul
title Kerlen - Language 002 - Step 500
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Не найдено окружение Python. Проверьте папку проекта.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u -m inference.run --adapter models/kerlen/language002-01/step-500
if errorlevel 1 pause
