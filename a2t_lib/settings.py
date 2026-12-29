"""Настройки между запусками: .a2t/settings.json в папке программы.

Файл общий для окна и команд: словарь и набор моделей, выбранные в окне, действуют и в заданиях,
запущенных командами. Прежний файл из %APPDATA% читается, пока нового нет.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from a2t_lib.workspace import home, write_json

# Только эти ключи читаются и пишутся; всё остальное в файле игнорируется.
SETTINGS_KEYS: dict[str, type] = {
    "mode": str,
    "profile": str,
    "primary_model": str,
    "verify_model": str,
    "voters": list,
    "llm_check": bool,
    "llm_model": str,
    "dictionary_path": str,
    "corrections_path": str,
    "output_dir": str,
    "library_dir": str,
    "diarize": bool,
    "diarizer": str,
    "speakers": str,
    "speaker_names": list,
    "wait_gpu": bool,
    "appearance": str,
    "docx_timestamps": bool,
    "whisper": dict,
    "summary_model": str,
    "summary_ctx": str,
}


def settings_path() -> Path:
    return home() / "settings.json"


def legacy_path() -> Path:
    base = os.environ.get("APPDATA")
    root = Path(base) if base else Path.home() / ".config"
    return root / "audio2text" / "settings.json"


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """Читает настройки; повреждённый или чужой файл даёт пустой словарь, а не ошибку."""
    if path is None:
        path = settings_path()
        if not path.is_file():
            path = legacy_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        key: value
        for key, kind in SETTINGS_KEYS.items()
        if isinstance(value := data.get(key), kind)
    }


def save_settings(values: dict[str, Any], path: Path | None = None) -> None:
    """Атомарно сохраняет известные ключи; ошибки записи не мешают работе приложения."""
    data = {k: v for k, v in values.items() if isinstance(v, SETTINGS_KEYS.get(k, type(None)))}
    try:
        write_json(path or settings_path(), data)
    except OSError:
        pass
