@echo off
rem Abre la aplicacion de analisis de partidos (app_partido.py)
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo No encuentro el entorno venv. Crealo con:  python -m venv venv  y  venv\Scripts\pip install -r requirements.txt
  pause
  exit /b 1
)
venv\Scripts\python.exe -X utf8 app_partido.py %1
if errorlevel 1 pause
