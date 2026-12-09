@echo off
title Namma Railway - Surveillance & Command Centre
echo ============================================================
echo   NAMMA RAILWAY - RAILWAY STATION SURVEILLANCE SYSTEM
echo   AI-Powered CCTV Intrusion Detection & Crowd Analytics
echo ============================================================
echo.
cd /d "%~dp0surv_proj\Surveillance_Project"
streamlit run app.py
pause
