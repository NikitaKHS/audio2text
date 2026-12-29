"""Экспорт итогового текста в Word (.docx).

Источник — итоговый *.txt, который пишут оба движка:
  [00:00:01.000 -> 00:00:04.500] текст              (без разделения по говорящим)
  [00:00:01] Терапевт: текст                         (с разделением по говорящим)
Разбор текста и сборка абзацев — чистые функции; python-docx нужен только для save_docx.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

_ENTRY_RE = re.compile(
    r"^\[(\d+):(\d{2}):(\d{2}(?:\.\d+)?)(?:\s*->\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?))?\]\s*(.*)$",
    re.DOTALL,
)
# «Имя: текст» — имя короткое, без точек и переносов, чтобы не принять за него фразу.
_SPEAKER_RE = re.compile(r"^([^\n:.!?]{1,40}):\s+(.*)$", re.DOTALL)

# Пометки в тексте: [неразборчиво], [смеётся].
_MARK_RE = re.compile(r"(\[[^\]]*\])")

PARAGRAPH_GAP = 2.0
PARAGRAPH_MAX_CHARS = 700
FONT = "Cambria"


@dataclass(frozen=True)
class TranscriptEntry:
    start: float | None
    end: float | None
    text: str
    speaker: str = ""


def format_clock(seconds: float) -> str:
    total = int(max(0.0, seconds))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _seconds(h: str, m: str, s: str) -> float:
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_transcript_text(content: str) -> list[TranscriptEntry]:
    """Итоговый txt → реплики. Строки-заголовки (#) пропускаются."""
    entries: list[TranscriptEntry] = []
    for block in content.replace("\r\n", "\n").split("\n\n"):
        block = block.strip()
        if not block or block.startswith("#"):
            continue
        m = _ENTRY_RE.match(block)
        if not m:
            entries.append(TranscriptEntry(None, None, " ".join(block.split())))
            continue
        start = _seconds(m.group(1), m.group(2), m.group(3))
        end = _seconds(m.group(4), m.group(5), m.group(6)) if m.group(4) else None
        body = " ".join(m.group(7).split())
        speaker = ""
        # Формат с говорящими — только таймкод начала, без «->».
        if end is None:
            sm = _SPEAKER_RE.match(body)
            if sm:
                speaker, body = sm.group(1).strip(), sm.group(2).strip()
        if body:
            entries.append(TranscriptEntry(start, end, body, speaker))
    return entries


def merge_entries(
    entries: Sequence[TranscriptEntry],
    max_gap: float = PARAGRAPH_GAP,
    max_chars: int = PARAGRAPH_MAX_CHARS,
) -> list[TranscriptEntry]:
    """Склеивает короткие сегменты Whisper в абзацы: тот же говорящий, пауза < max_gap."""
    merged: list[TranscriptEntry] = []
    for entry in entries:
        if merged:
            last = merged[-1]
            same_speaker = last.speaker == entry.speaker
            short_pause = (
                last.end is not None
                and entry.start is not None
                and entry.start - last.end < max_gap
            )
            fits = len(last.text) + len(entry.text) < max_chars
            if same_speaker and short_pause and fits:
                merged[-1] = TranscriptEntry(
                    last.start, entry.end, f"{last.text} {entry.text}", last.speaker
                )
                continue
        merged.append(entry)
    return merged


def document_title(audio_name: str, when: date) -> str:
    return f"{Path(audio_name).stem} — {when.strftime('%d.%m.%Y')}"


@dataclass(frozen=True)
class DocParagraph:
    timestamp: str
    speaker: str
    text: str


def build_paragraphs(
    entries: Sequence[TranscriptEntry], timestamps: bool = True
) -> list[DocParagraph]:
    return [
        DocParagraph(
            format_clock(e.start) if timestamps and e.start is not None else "",
            e.speaker,
            e.text,
        )
        for e in merge_entries(entries)
    ]


def save_docx(
    transcript_path: Path,
    out_path: Path,
    *,
    audio_name: str,
    when: date,
    timestamps: bool = True,
) -> Path:
    """Читает итоговый txt и пишет аккуратный .docx. Возвращает путь к файлу.

    Время и имя выделены жирным, пометки вида [неразборчиво] — жёлтым, внизу номер
    страницы. Автор документа не заполняется.
    """
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    entries = parse_transcript_text(Path(transcript_path).read_text(encoding="utf-8"))
    title = document_title(audio_name, when)
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2)
    section.left_margin = section.right_margin = Cm(2.2)
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.05
    heading = doc.add_heading(title, level=1)
    heading.paragraph_format.space_after = Pt(10)
    for run in heading.runs:
        run.font.name = FONT
        run.font.size = Pt(16)
        run.font.color.rgb = RGBColor(0, 0, 0)

    for paragraph in build_paragraphs(entries, timestamps):
        p = doc.add_paragraph()
        lead = f"[{paragraph.timestamp}] " if paragraph.timestamp else ""
        if paragraph.speaker:
            lead += f"{paragraph.speaker}: "
        if lead:
            p.add_run(lead).bold = True
        for part in _MARK_RE.split(paragraph.text):
            if part:
                run = p.add_run(part)
                if _MARK_RE.fullmatch(part):
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    number = OxmlElement("w:fldSimple")
    number.set(qn("w:instr"), "PAGE")
    footer._p.append(number)
    # python-docx подставляет автором себя.
    doc.core_properties.author = ""
    doc.core_properties.title = title

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path
