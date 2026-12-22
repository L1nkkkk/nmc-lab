@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3 -m venv .venv
    )
    if errorlevel 1 goto failure
)
".venv\Scripts\python.exe" -m pip install "Pillow>=10"
if errorlevel 1 goto failure
".venv\Scripts\python.exe" prepare.py hero
if errorlevel 1 goto failure
echo Ready: %~dp0..\..\..\data\nsc13\ready\Whirlwind-4K.glb
pause
exit /b 0
:failure
echo Build failed. See README.md and the log above.
pause
exit /b 1
