@echo off
REM Cortex Server mit Falcon3-10B (schlau, DE/EN, ~68 TPS)
REM Web-UI + OpenAI-API auf http://localhost:8000
cd /d %~dp0
set PYTHON=python
if exist "C:\cortex\bitnet-gpu\venv\Scripts\python.exe" set PYTHON=C:\cortex\bitnet-gpu\venv\Scripts\python.exe
if exist "%~dp0venv\Scripts\python.exe" set PYTHON=%~dp0venv\Scripts\python.exe
set BITNET_CKPT=model_state_int2_falcon10b.pt
%PYTHON% server.py --port 8000
pause
