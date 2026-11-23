@echo off
setlocal
cd /d "%~dp0"

set "PY=python"
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"

%PY% --version >nul 2>nul
if errorlevel 1 goto python_missing

%PY% -c "import PyInstaller, PIL, tkinterdnd2" >nul 2>nul
if errorlevel 1 (
    echo Installing build dependencies...
    %PY% -m pip install "pyinstaller>=6" "pillow>=10,<12" "tkinterdnd2>=0.4.3,<0.5"
    if errorlevel 1 goto build_failed
)

%PY% tools\build_frozen.py %*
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
