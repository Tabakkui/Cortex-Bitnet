@echo off
REM Cortex Server mit dem 2B-BitNet (schnell, ~170-217 TPS, schwach auf Deutsch)
REM Web-UI + OpenAI-API auf http://localhost:8000
cd /d %~dp0
set PYTHON=python
if exist "C:\cortex\bitnet-gpu\venv\Scripts\python.exe" set PYTHON=C:\cortex\bitnet-gpu\venv\Scripts\python.exe
if exist "%~dp0venv\Scripts\python.exe" set PYTHON=%~dp0venv\Scripts\python.exe
%PYTHON% server.py --port 8000
pause
