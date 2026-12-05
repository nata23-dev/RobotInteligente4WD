@echo off
setlocal
rem Abre la aplicacion con el .venv de la RAIZ y el directorio de trabajo en la carpeta
rem de la app (03_Codigos_Fuente\05_Integracion_del_Sistema). Acepta los mismos
rem argumentos que main.py, por ejemplo --smoke-ui.
cd /d "%~dp0"
set "RAIZ=%~dp0"
set "APP=03_Codigos_Fuente\05_Integracion_del_Sistema"
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: ejecute INSTALAR.bat primero.
  pause
  exit /b 1
)
if not exist "%APP%\main.py" (
  echo ERROR: no se encontro %APP%\main.py. No mueva este archivo de la carpeta raiz.
  pause
  exit /b 1
)
cd /d "%RAIZ%%APP%"
"%RAIZ%.venv\Scripts\python.exe" main.py %*
if errorlevel 1 (
  echo ERROR: la aplicacion termino con un error. Revise la consola y %APP%\logs\robot.log.
  pause
  exit /b 1
)
