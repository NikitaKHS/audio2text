"""Чтение, проверка и сохранение готового транскрипта для окна ручной правки.

Чистый модуль без Tk и без модели: разбирает наш TXT-формат
(«[HH:MM:SS.mmm -> HH:MM:SS.mmm] текст» или с говорящими «[HH:MM:SS] Имя: текст»),
находит сегменты из *_review.txt и атомарно переписывает TXT/plain/SRT.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from a2t_lib.diarize import (
    SpeakerParagraph,
    paragraphs_to_plain,
    paragraphs_to_txt,
)
from a2t_lib.engine import _write_text
from a2t_lib.postprocess import Segment, segments_to_plain, segments_to_srt, segments_to_txt
from a2t_lib.timestamps import ts_srt

_TS = r"(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)"
SEGMENT_RE = re.compile(rf"^\[{_TS} -> {_TS}\][ \t]*(.*)$", re.DOTALL)
SPEAKER_RE = re.compile(rf"^\[{_TS}\][ \t]*([^:\n]{{1,40}}):[ \t]*(.*)$", re.DOTALL)
REVIEW_LINE_RE = re.compile(rf"^\[{_TS} -> {_TS}\]", re.MULTILINE)

AUDIO_EXTENSIONS = (
    ".m4a",
    ".mp3",
    ".wav",
    ".ogg",
    ".opus",
    ".flac",
    ".webm",
    ".mp4",
    ".mkv",
    ".mov",
)
# суффикс итогового TXT → (суффикс plain, суффикс srt, суффикс review)
OUTPUT_SUFFIXES = {
    "_high_accuracy.txt": (
        "_high_accuracy_plain.txt",
        "_high_accuracy.srt",
        "_high_accuracy_review.txt",
    ),
    "_final.txt": ("_final_plain.txt", "_final.srt", "_review.txt"),
}


@dataclass
class Entry:
    start: float
    end: float | None
    text: str
    speaker: str = ""


@dataclass
class Transcript:
    entries: list[Entry]
    with_speakers: bool = False
    prefix: str = ""  # заголовок «# …» и пустые строки до первой реплики — без изменений
    trailing_newline: bool = False
    flagged: set[int] = field(default_factory=set)

    def end_of(self, index: int) -> float | None:
        """Конец реплики; у формата с говорящими — начало следующей."""
        entry = self.entries[index]
        if entry.end is not None:
            return entry.end
        if index + 1 < len(self.entries):
            return self.entries[index + 1].start
        return None


@dataclass(frozen=True)
class TranscriptFiles:
    txt: Path
    plain: Path | None
    srt: Path | None
    review: Path | None
    stem: str


def _secs(h: str, m: str, s: str) -> float:
    return int(h) * 3600 + int(m) * 60 + float(s)


def clean_text(text: str) -> str:
    """Пустая строка внутри реплики сломала бы формат — склеиваем пробелы и переводы строк."""
    return " ".join(text.split())


def parse_transcript(content: str) -> Transcript:
    """Разбирает TXT-транскрипт; неизвестные блоки (комментарии) пропускаются."""
    content = content.replace("\r\n", "\n")
    entries: list[Entry] = []
    with_speakers = False
    prefix_end: int | None = None
    pos = 0
    for block in re.split(r"(\n\s*\n)", content):
        block_start = pos
        pos += len(block)
        stripped = block.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = SEGMENT_RE.match(stripped)
        if m:
            entry = Entry(_secs(*m.group(1, 2, 3)), _secs(*m.group(4, 5, 6)), m.group(7))
        else:
            m = SPEAKER_RE.match(stripped)
            if not m:
                continue
            with_speakers = True
            entry = Entry(_secs(*m.group(1, 2, 3)), None, m.group(5), m.group(4).strip())
        entry.text = clean_text(entry.text)
        if prefix_end is None:
            prefix_end = block_start + (len(block) - len(block.lstrip()))
        entries.append(entry)
    prefix = content[:prefix_end] if prefix_end is not None else ""
    return Transcript(
        entries,
        with_speakers=with_speakers,
        prefix=prefix,
        trailing_newline=content.endswith("\n"),
    )


def parse_review_ranges(content: str) -> list[tuple[float, float]]:
    """Интервалы «[a -> b]» в начале строк *_review.txt (Whisper и GigaAM)."""
    ranges = []
    for m in REVIEW_LINE_RE.finditer(content.replace("\r\n", "\n")):
        ranges.append((_secs(*m.group(1, 2, 3)), _secs(*m.group(4, 5, 6))))
    return ranges


def flag_entries(transcript: Transcript, ranges: list[tuple[float, float]]) -> set[int]:
    """Индексы реплик, которые пересекаются с сомнительными интервалами."""
    flagged: set[int] = set()
    for i, entry in enumerate(transcript.entries):
        start = entry.start
        end = transcript.end_of(i)
        if end is None or end <= start:
            end = start + 0.001
        # Таймкоды округлены до миллисекунд — допуск, чтобы стык не считался пересечением.
        if any(r_start < end - 0.0005 and r_end > start + 0.0005 for r_start, r_end in ranges):
            flagged.add(i)
    return flagged


def transcript_files(txt_path: Path) -> TranscriptFiles:
    """Соседние файлы того же прогона: plain, srt и review (если существуют)."""
    txt_path = Path(txt_path)
    name = txt_path.name
    for suffix, (plain_sfx, srt_sfx, review_sfx) in OUTPUT_SUFFIXES.items():
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            folder = txt_path.parent

            def existing(sfx: str, stem: str = stem, folder: Path = folder) -> Path | None:
                candidate = folder / f"{stem}{sfx}"
                return candidate if candidate.is_file() else None

            return TranscriptFiles(
                txt_path, existing(plain_sfx), existing(srt_sfx), existing(review_sfx), stem
            )
    return TranscriptFiles(txt_path, None, None, None, txt_path.stem)


def guess_audio(files: TranscriptFiles, hints: list[Path] | None = None) -> Path | None:
    """Ищет исходную запись: сначала подсказки (поле GUI), затем рядом с транскриптом."""
    for hint in hints or []:
        if hint and hint.is_file() and hint.stem == files.stem:
            return hint
    for ext in AUDIO_EXTENSIONS:
        for variant in (ext, ext.upper()):
            candidate = files.txt.parent / f"{files.stem}{variant}"
            if candidate.is_file():
                return candidate
    return None


def load_transcript(txt_path: Path) -> tuple[Transcript, TranscriptFiles]:
    files = transcript_files(txt_path)
    transcript = parse_transcript(files.txt.read_text(encoding="utf-8"))
    if files.review:
        ranges = parse_review_ranges(files.review.read_text(encoding="utf-8"))
        transcript.flagged = flag_entries(transcript, ranges)
    return transcript, files


def _live_entries(transcript: Transcript) -> list[tuple[int, Entry]]:
    return [(i, e) for i, e in enumerate(transcript.entries) if clean_text(e.text)]


def render(transcript: Transcript) -> dict[str, str]:
    """Тексты для txt/plain/srt; удалённые (пустые) реплики не попадают никуда."""
    live = _live_entries(transcript)
    if transcript.with_speakers:
        paragraphs = []
        for i, e in live:
            end = transcript.end_of(i)
            if end is None or end <= e.start:
                # У последней реплики конца в TXT нет — оцениваем по темпу речи для SRT.
                end = e.start + max(2.0, 0.4 * len(e.text.split()))
            paragraphs.append(SpeakerParagraph(e.start, end, e.speaker, e.text))
        body = paragraphs_to_txt(paragraphs).rstrip("\n")
        plain = paragraphs_to_plain(paragraphs)
        srt = "\n".join(
            f"{n}\n{ts_srt(p.start)} --> {ts_srt(p.end)}\n{p.speaker}: {p.text}\n"
            for n, p in enumerate(paragraphs, 1)
        )
    else:
        segments = [
            Segment(e.start, e.end if e.end is not None else e.start, clean_text(e.text))
            for _, e in live
        ]
        body = segments_to_txt(segments)
        plain = segments_to_plain(segments) + "\n"
        srt = segments_to_srt(segments)
    txt = transcript.prefix + body + ("\n" if transcript.trailing_newline else "")
    return {"txt": txt, "plain": plain, "srt": srt}


def save_transcript(transcript: Transcript, files: TranscriptFiles) -> list[Path]:
    """Атомарно переписывает TXT и существующие plain/SRT. Возвращает записанные пути."""
    for entry in transcript.entries:
        entry.text = clean_text(entry.text)
    rendered = render(transcript)
    written = [files.txt]
    _write_text(files.txt, rendered["txt"])
    for key, path in (("plain", files.plain), ("srt", files.srt)):
        if path is not None:
            _write_text(path, rendered[key])
            written.append(path)
    return written
