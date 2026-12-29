@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.bat
if errorlevel 1 goto :error

".venv\Scripts\python.exe" -c "from importlib.metadata import version; assert (version('faster-whisper'), version('tqdm'), version('customtkinter'), version('python-docx'), version('sounddevice')) == ('1.2.1', '4.69.0', '6.0.0', '1.2.0', '0.5.2') and int(version('av').split('.')[0]) < 19" >nul 2>nul
if errorlevel 1 call setup.bat
if errorlevel 1 goto :error

where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  ".venv\Scripts\python.exe" -c "from importlib.metadata import version; assert (version('nvidia-cublas-cu12'), version('nvidia-cuda-nvrtc-cu12'), version('nvidia-cudnn-cu12')) == ('12.9.2.10', '12.9.86', '9.24.0.43')" >nul 2>nul
  if errorlevel 1 call setup.bat
  if errorlevel 1 goto :error
)

rem Drag-and-drop is optional: install it quietly, the app works without it.
".venv\Scripts\python.exe" -c "import tkinterdnd2" >nul 2>nul
if errorlevel 1 ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q tkinterdnd2==0.4.3 >nul 2>nul

".venv\Scripts\python.exe" transcribe_gui.py
if errorlevel 1 goto :run_error
exit /b 0

:run_error
echo audio2text exited with an error.
pause
exit /b 1

:error
echo Failed to prepare audio2text.
pause
exit /b 1
