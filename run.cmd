@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHON=python"
if exist "%USERPROFILE%\anaconda3\python.exe" (
    set "PYTHON=%USERPROFILE%\anaconda3\python.exe"
    set "PATH=%USERPROFILE%\anaconda3\Library\bin;%USERPROFILE%\anaconda3;%PATH%"
)
if exist ".venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"
"%PYTHON%" -u simulation.py %*
set "rc=%ERRORLEVEL%"
if not "%rc%"=="0" echo Check the error above and the setup steps in README.md.
if "%~1"=="" pause
exit /b %rc%

