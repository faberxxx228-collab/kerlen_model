@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
title Обучение Kerlen
".venv\Scripts\python.exe" -X utf8 -u -m evaluation.classroom
if errorlevel 1 pause
