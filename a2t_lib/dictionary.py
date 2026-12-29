"""Глобальный словарь замен: имена и термины, которые модель всегда пишет неверно.

В отличие от JSON ручных исправлений (привязаны к файлу и времени), словарь
применяется ко всем записям. Формат файла — JSON, один из двух вариантов:

    {"Оливер Закс": "Оливер Сакс", "гештальд": "гештальт"}

    {"replacements": [
        {"find": "гештальд", "replace": "гештальт"},
        {"find": "КПТ", "replace": "КПТ", "ignore_case": false},
        {"find": "эго-", "replace": "эго-", "whole_word": false}
    ]}

По умолчанию ищется целое слово без учёта регистра.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from a2t_lib.postprocess import Segment
from a2t_lib.timestamps import format_ts


@dataclass(frozen=True)
class Replacement:
    find: str
    replace: str
    whole_word: bool = True
    ignore_case: bool = True
    pattern: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        body = re.escape(self.find)
        if self.whole_word:
            body = rf"(?<!\w){body}(?!\w)"
        flags = re.IGNORECASE if self.ignore_case else 0
        object.__setattr__(self, "pattern", re.compile(body, flags))


def parse_dictionary(data: object) -> list[Replacement]:
    """Разбирает JSON-словарь; бросает ValueError с понятным текстом."""
    if isinstance(data, dict) and "replacements" in data:
        data = data["replacements"]
    items: list[Replacement] = []
    if isinstance(data, dict):
        for find, replace in data.items():
            if not isinstance(replace, str):
                raise ValueError(f"Словарь: замена для {find!r} должна быть строкой")
            if find.strip():
                items.append(Replacement(find, replace))
        return items
    if not isinstance(data, list):
        raise ValueError("Словарь должен быть JSON-объектом или списком замен")
    for i, row in enumerate(data, start=1):
        if not isinstance(row, dict) or "find" not in row or "replace" not in row:
            raise ValueError(f"Словарь: запись №{i} должна содержать find и replace")
        find = str(row["find"])
        if not find.strip():
            continue
        items.append(
            Replacement(
                find,
                str(row["replace"]),
                whole_word=bool(row.get("whole_word", True)),
                ignore_case=bool(row.get("ignore_case", True)),
            )
        )
    return items


def load_dictionary(path: Path | None) -> list[Replacement]:
    if path is None:
        return []
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Словарь {Path(path).name}: некорректный JSON ({exc})") from exc
    return parse_dictionary(data)


def apply_dictionary(
    segments: list[Segment], replacements: list[Replacement]
) -> tuple[list[Segment], list[str]]:
    """Применяет все замены ко всем сегментам; возвращает новые сегменты и журнал."""
    if not replacements:
        return list(segments), []
    log: list[str] = []
    totals = [0] * len(replacements)
    output: list[Segment] = []
    for segment in segments:
        text = segment.text
        for i, item in enumerate(replacements):
            before = text
            text, count = item.pattern.subn(lambda _m, r=item.replace: r, text)
            if count and text != before:
                totals[i] += count
                times = f" ×{count}" if count > 1 else ""
                log.append(
                    f"[{format_ts(segment.start)} -> {format_ts(segment.end)}] "
                    f"{item.find!r} → {item.replace!r}{times}"
                )
        output.append(
            Segment(segment.start, segment.end, text, segment.avg_logprob, segment.no_speech_prob)
        )
    used = sum(1 for n in totals if n)
    log.append(f"Итого по словарю: {sum(totals)} замен, сработало {used} из {len(replacements)}")
    return output, log
