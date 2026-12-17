@echo off
title Satellite Orbit Prediction - Mission Control
cd /d "%~dp0"
echo ========================================================
echo   SATELLITE ORBIT PREDICTION - MISSION CONTROL LAUNCHER
echo ========================================================
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)
start "" "http://localhost:8502"
streamlit run app.py --server.port 8502 --server.headless true
pause
