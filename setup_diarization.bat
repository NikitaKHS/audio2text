@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Сначала запустите setup.bat
    pause
    exit /b 1
)

rem С PyPI на Windows ставится CPU-сборка PyTorch; уже установленная CUDA-сборка не меняется.
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
    echo NVIDIA GPU найдена. Проверка PyTorch с CUDA 12.8...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 (
        echo Ошибка установки PyTorch CUDA.
        pause
        exit /b 1
    )
)

echo Голоса уже делит Nemotron. Этот файл ставит запасную модель pyannote.
echo Установка pyannote.audio...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-diarization.txt
if errorlevel 1 (
    echo Ошибка установки.
    pause
    exit /b 1
)

echo.
echo Однократная загрузка модели pyannote/speaker-diarization-community-1...
".venv\Scripts\python.exe" -m a2t_lib.diarize download
if errorlevel 1 (
    echo Модель не загружена. Запустите setup_diarization.bat ещё раз.
    pause
    exit /b 1
)

echo Готово. Перезапустите audio2text и выберите pyannote в настройках, раздел «Голоса».
pause
