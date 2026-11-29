@echo off
setlocal
cd /d "%~dp0"

set "PY=python"
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 --version >nul 2>nul
    if not errorlevel 1 set "PY=py -3.12"
)

%PY% --version >nul 2>nul
if errorlevel 1 goto python_missing

if not exist ".build-venv\Scripts\python.exe" (
    echo Creating an isolated build environment...
    %PY% -m venv .build-venv
    if errorlevel 1 goto build_failed
)

set "BUILD_PY=.build-venv\Scripts\python.exe"
%BUILD_PY% tools\build_frozen.py --install-deps %*
if errorlevel 1 goto build_failed

echo.
echo Build completed. Output is in the dist folder.
pause
exit /b 0

:python_missing
echo Python 3 was not found. Install Python 3.10 or newer and try again.
goto failed

:build_failed
echo.
echo Build failed. Check the messages above.

:failed
pause
exit /b 1
