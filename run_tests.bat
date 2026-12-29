@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.bat
if errorlevel 1 goto :error

rem Installed packages must match the requirements files, otherwise setup.bat updates them.
set "CHECK=import sys; from importlib.metadata import version; from packaging.requirements import Requirement; lines = (line.split('#')[0].strip() for line in open(sys.argv[1], encoding='utf-8')); assert all(r.specifier.contains(version(r.name)) for r in map(Requirement, filter(None, lines)))"

".venv\Scripts\python.exe" -c "%CHECK%" requirements.txt >nul 2>nul
if errorlevel 1 call setup.bat
if errorlevel 1 goto :error

where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  ".venv\Scripts\python.exe" -c "%CHECK%" requirements-gpu.txt >nul 2>nul
  if errorlevel 1 call setup.bat
  if errorlevel 1 goto :error
)

".venv\Scripts\python.exe" -m unittest discover -s tests -v
if errorlevel 1 goto :test_error
exit /b 0

:test_error
echo Tests failed.
pause
exit /b 1

:error
echo Failed to prepare the test environment.
pause
exit /b 1
