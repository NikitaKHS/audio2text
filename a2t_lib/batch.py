"""Список записей для расшифровки: порядок и повторы."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path


def natural_key(path: Path) -> list[object]:
    """«запись 2» раньше «запись 10»."""
    return [
        int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", path.name)
    ]


def ordered_files(paths: Iterable[Path | str]) -> list[Path]:
    """Записи по порядку названий, каждая один раз."""
    unique: dict[str, Path] = {}
    for raw in paths:
        path = Path(raw)
        unique.setdefault(str(path.resolve()).casefold(), path)
    return sorted(unique.values(), key=natural_key)
