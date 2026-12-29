@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :install

where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher "py" not found. Install Python 3.13 from https://www.python.org/downloads/
  pause
  exit /b 1
)

rem The Russian mode needs Python 3.11 - 3.13, so the newest suitable version is used.
set "PYVER="
for %%v in (3.13 3.12 3.11) do if not defined PYVER (
  py -0 2>nul | findstr /c:"%%v" >nul && set "PYVER=%%v"
)
if not defined PYVER (
  echo Python 3.11 - 3.13 not found. Whisper will work, but the Russian mode will not install.
  set "PYVER=3"
)

echo Creating local virtual environment...
py -%PYVER% -m venv .venv
if errorlevel 1 exit /b 1

:install

echo Installing verified dependencies...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 exit /b 1

where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  echo NVIDIA GPU detected. Installing CUDA 12 and cuDNN 9 runtime...
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-gpu.txt
  if errorlevel 1 exit /b 1
)

echo.
echo audio2text is ready.
exit /b 0
