@echo off
cd /d "%~dp0"
py Robot4WD_Unificado.py
if errorlevel 1 pause
