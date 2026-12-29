@echo off
setlocal
chcp 65001 >nul
rem Создаёт ярлык audio2text на рабочем столе: окно приложения без консоли (pythonw).
rem Зависимости проверяет и ставит run_gui.bat; запустите его, если что-то сломалось.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" call setup.bat
if not exist ".venv\Scripts\pythonw.exe" (
  echo Не найдено окружение .venv. Запустите setup.bat.
  pause
  exit /b 1
)
set "A2T_DIR=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$dir = $env:A2T_DIR.TrimEnd('\');" ^
  "$desktop = [Environment]::GetFolderPath('Desktop');" ^
  "$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop 'audio2text.lnk'));" ^
  "$link.TargetPath = Join-Path $dir '.venv\Scripts\pythonw.exe';" ^
  "$q = [char]34; $link.Arguments = $q + (Join-Path $dir 'transcribe_gui.py') + $q;" ^
  "$link.WorkingDirectory = $dir;" ^
  "$link.IconLocation = (Join-Path $dir 'assets\audio2text.ico') + ',0';" ^
  "$link.WindowStyle = 1;" ^
  "$link.Description = 'audio2text - transcription';" ^
  "$link.Save();" ^
  "Write-Host ('Ярлык создан: ' + (Join-Path $desktop 'audio2text.lnk'))"
if errorlevel 1 (
  echo Не удалось создать ярлык.
  pause
  exit /b 1
)
pause
