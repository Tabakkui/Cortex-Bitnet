@echo off
REM Terminal-Chat mit Falcon3-10B (deutsch, kurze Antworten)
cd /d %~dp0
set PYTHON=python
if exist "C:\cortex\bitnet-gpu\venv\Scripts\python.exe" set PYTHON=C:\cortex\bitnet-gpu\venv\Scripts\python.exe
if exist "%~dp0venv\Scripts\python.exe" set PYTHON=%~dp0venv\Scripts\python.exe
set BITNET_CKPT=model_state_int2_falcon10b.pt
%PYTHON% chat.py --max 256 --system "Du bist ein hilfreicher Assistent. Antworte kurz und direkt."
pause
