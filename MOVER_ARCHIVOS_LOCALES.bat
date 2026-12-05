@echo off
setlocal
rem M24c: mueve los archivos PRIVADOS de esta laptop (config.local.json,
rem autonomy.local*.json y respaldos, logs\) de la raiz antigua a
rem 03_Codigos_Fuente\05_Integracion_del_Sistema. Nunca sobrescribe, no borra
rem nada, no muestra el contenido de los archivos y no usa Git.
cd /d "%~dp0"
set "APP=03_Codigos_Fuente\05_Integracion_del_Sistema"
set "SCRIPT=%APP%\tools\migracion\mover_archivos_locales.py"
if not exist "%SCRIPT%" (
  echo ERROR: no se encontro %SCRIPT%. Haga git pull primero.
  pause
  exit /b 1
)
set "ROBOT_PY="
if exist ".venv\Scripts\python.exe" set "ROBOT_PY=.venv\Scripts\python.exe"
if not defined ROBOT_PY if exist ".runtime\python.exe" set "ROBOT_PY=.runtime\python.exe"
if defined ROBOT_PY goto ejecutar
py -3 --version >nul 2>&1
if errorlevel 1 goto sinpython
set "ROBOT_PY=py -3"
:ejecutar
%ROBOT_PY% -I "%SCRIPT%" --raiz "%~dp0." %*
set "CODIGO=%ERRORLEVEL%"
pause
exit /b %CODIGO%
:sinpython
echo ERROR: no se encontro Python. Ejecute INSTALAR.bat primero.
pause
exit /b 1
