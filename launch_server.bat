@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "BASE_DIR=%~dp0"
set "PY_CMD="

REM 1) Buscar Python 3.8+ real (descarta stub falso de Microsoft Store)
call :find_python
if defined PY_CMD goto :run_launcher

REM 2) Si no esta instalado, ofrecer instalacion con winget
echo.
echo [!] No se encontro Python 3.8+ en este equipo.
where winget >nul 2>&1
if errorlevel 1 (
    echo [!] winget no esta disponible.
    echo     Instala Python 3.12 desde: https://www.python.org/downloads/
    echo     (Marca "Add python.exe to PATH" y vuelve a abrir launch_server.bat)
    goto :fail
)

set /p "INST_PY=¿Instalar Python 3.12 automaticamente con winget (solo usuario)? (S/n): "
if /i "%INST_PY%"=="n" goto :fail
if /i "%INST_PY%"=="no" goto :fail

echo [*] Instalando Python 3.12...
winget install --id Python.Python.3.12 -e --source winget --scope user --accept-package-agreements --accept-source-agreements
if errorlevel 1 (
    echo [!] Error al instalar Python con winget.
    goto :fail
)

call :find_python
if not defined PY_CMD (
    echo [!] Python se instalo, pero esta ventana aun no lo ve.
    echo     Cierrala y vuelve a ejecutar launch_server.bat.
    goto :fail
)

:run_launcher
%PY_CMD% "%BASE_DIR%launcher.py" %*
set "RC=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RC%

:fail
if "%~1"=="" pause
exit /b 1

:find_python
set "PY_CMD="
where py >nul 2>&1
if not errorlevel 1 (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,8) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3" & goto :eof
)
where python >nul 2>&1
if not errorlevel 1 (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3,8) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python" & goto :eof
)
where python3 >nul 2>&1
if not errorlevel 1 (
    python3 -c "import sys; sys.exit(0 if sys.version_info >= (3,8) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python3" & goto :eof
)
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3,8) else 1)" >nul 2>&1
        if not errorlevel 1 set PY_CMD="%%~D\python.exe" & goto :eof
    )
)
for /d %%D in ("%ProgramFiles%\Python3*") do (
    if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3,8) else 1)" >nul 2>&1
        if not errorlevel 1 set PY_CMD="%%~D\python.exe" & goto :eof
    )
)
goto :eof
