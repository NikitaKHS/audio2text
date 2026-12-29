"""Перетаскивание аудиофайла в окно (tkinterdnd2, необязательная зависимость)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

try:
    from tkinterdnd2 import TkinterDnD

    # Примешивается к окну: даёт drop_target_register/dnd_bind самому CTk.
    DnDMixin: type = TkinterDnD.DnDWrapper
except Exception:  # pragma: no cover - зависимость необязательна
    TkinterDnD = None
    DnDMixin = object

AUDIO_EXTENSIONS = frozenset(
    {".m4a", ".mp3", ".wav", ".ogg", ".opus", ".flac", ".webm", ".mp4", ".mkv", ".mov"}
)


def audio_files(paths: Iterable[str]) -> list[Path]:
    """Существующие файлы с аудио/видео-расширением из списка брошенных (папки и прочее — мимо)."""
    found: list[Path] = []
    for raw in paths:
        path = Path(raw.strip())
        if path.suffix.lower() in AUDIO_EXTENSIONS and path.is_file():
            found.append(path)
    return found


def enable_file_drop(root: Any, on_files: Callable[[list[Path]], None]) -> bool:
    """Регистрирует всё окно как цель перетаскивания. False, если tkdnd недоступен.

    customtkinter.CTk не наследует TkinterDnD.Tk, поэтому окно примешивает DnDMixin,
    а библиотека tkdnd загружается в его интерпретатор здесь.
    """
    if TkinterDnD is None or not isinstance(root, DnDMixin):
        return False
    try:
        root.TkdndVersion = TkinterDnD._require(root)
    except Exception:
        return False

    def handle(event: Any) -> str:
        on_files(audio_files(root.tk.splitlist(event.data)))
        return getattr(event, "action", "copy")

    root.drop_target_register("DND_Files")
    root.dnd_bind("<<Drop>>", handle)
    return True
