@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Сначала запустите setup.bat
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -c "import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))"
if errorlevel 1 (
    echo Русскому режиму нужен Python 3.11, 3.12 или 3.13, а программа установлена на другом.
    echo Поставьте Python 3.13 с python.org, удалите папку .venv и запустите setup.bat ещё раз.
    pause
    exit /b 1
)

rem С PyPI на Windows ставится CPU-сборка PyTorch, и GigaAM не использует видеокарту.
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
    echo NVIDIA GPU найдена. Установка PyTorch с CUDA 12.8...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 (
        echo Ошибка установки PyTorch CUDA.
        pause
        exit /b 1
    )
)

echo Установка русского режима GigaAM, разделения голосов и сверки...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-accuracy.txt
if errorlevel 1 (
    echo Ошибка установки.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -c "import torch; print('GigaAM устройство:', 'CUDA · ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo Готово. Пример запуска:
echo .venv\Scripts\python.exe transcribe_accuracy.py 1.m4a 2.m4a
pause
