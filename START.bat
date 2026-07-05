@echo off
title Research Agent
cd /d "%~dp0"
echo.
echo  ==========================================
echo   Research Agent - Starting...
echo  ==========================================
echo.
.venv\Scripts\python.exe demo_offline.py %*
pause
