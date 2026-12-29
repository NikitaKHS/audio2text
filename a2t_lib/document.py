"""Готовая расшифровка как документ: найти, показать, поправить, вернуть как было.

Правки описываются списком операций над номерами реплик и применяются все сразу или ни
одна: ошибка в одной не оставит текст наполовину исправленным. Перед каждой записью
прежние файлы копируются в папку .history рядом с расшифровкой.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from a2t_lib.diarize import format_clock
from a2t_lib.hypotheses import (
    RunData,
    Stream,
    Variant,
    data_path,
    final_stream,
    find_variants,
    inline_variants,
    load_data,
    model_streams,
    short_tags,
    spread_words,
)
from a2t_lib.models import model_title
from a2t_lib.transcript_io import (
    AUDIO_EXTENSIONS,
    Entry,
    Transcript,
    TranscriptFiles,
    clean_text,
    guess_audio,
    load_transcript,
    save_transcript,
    transcript_files,
)
from a2t_lib.voting import word_key

HISTORY_DIR = ".history"
HISTORY_KEEP = 50
UNCLEAR = "[неразборчиво]"
# Служебные файлы прогона: их нельзя принять за саму расшифровку.
SERVICE_SUFFIXES = ("_plain.txt", "_review.txt", "_corrections.txt", "_log.txt", "_raw.txt")
# Последняя реплика не имеет конца: оцениваем по обычному темпу речи.
SECONDS_PER_WORD = 0.4


class DocumentError(ValueError):
    """Понятная ошибка: что не так и что сделать."""


@dataclass
class Document:
    path: Path
    files: TranscriptFiles
    transcript: Transcript
    revision: str
    data: RunData | None = None
    _streams: dict[str, Stream] | None = field(default=None, repr=False)

    @property
    def entries(self) -> list[Entry]:
        return self.transcript.entries

    @property
    def streams(self) -> dict[str, Stream]:
        """Что услышала каждая модель; пусто, если данных прогона нет."""
        if self._streams is None:
            self._streams = model_streams(self.data) if self.data else {}
        return self._streams

    def end_of(self, index: int) -> float:
        entry = self.entries[index]
        end = self.transcript.end_of(index)
        if end is None or end <= entry.start:
            length = max(2.0, SECONDS_PER_WORD * len(entry.text.split()))
            end = entry.start + length
            if self.data and index == len(self.entries) - 1:
                # Медленную речь оценка обрезала бы, поэтому смотрим, где замолчали на записи.
                end = max(end, min(self.data.end, entry.start + 3 * length))
        return end


# ── Поиск файлов ─────────────────────────────────────────────────────────────


def _is_transcript(path: Path) -> bool:
    return path.suffix.lower() == ".txt" and not path.name.endswith(SERVICE_SUFFIXES)


def find_transcripts(folder: Path) -> list[Path]:
    """Расшифровки в папке и вложенных папках, без служебных файлов и копий."""
    found = []
    for path in sorted(Path(folder).rglob("*.txt")):
        if any(part.startswith((".", "_")) for part in path.relative_to(folder).parts[:-1]):
            continue
        if not _is_transcript(path):
            continue
        try:
            with path.open(encoding="utf-8") as handle:
                head = handle.read(4000)
        except (OSError, UnicodeDecodeError):
            continue
        if re.search(r"^\[\d{1,2}:\d{2}:\d{2}", head, re.MULTILINE):
            found.append(path)
    return found


def resolve_transcript(path: Path | str) -> Path:
    """Путь к расшифровке по ней самой, по аудиозаписи или по папке с одной расшифровкой."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        found = find_transcripts(path)
        if len(found) == 1:
            return found[0]
        names = ", ".join(p.name for p in found[:10])
        raise DocumentError(
            f"В папке {path} расшифровок: {len(found)}. Укажите файл. {names}".strip()
        )
    if path.suffix.lower() in AUDIO_EXTENSIONS:
        for suffix in ("_high_accuracy.txt", "_final.txt", ".txt"):
            candidate = path.with_name(path.stem + suffix)
            if candidate.is_file():
                return candidate
        raise DocumentError(f"Рядом с {path.name} нет расшифровки.")
    if not path.is_file():
        raise DocumentError(f"Файл не найден: {path}")
    if path.suffix.lower() != ".txt":
        raise DocumentError(f"{path.name}: нужен файл .txt с расшифровкой или аудиозапись.")
    if path.name.endswith(SERVICE_SUFFIXES):
        raise DocumentError(f"{path.name} — служебный файл. Откройте основной TXT расшифровки.")
    return path


def _revision(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:8]


def open_document(path: Path | str) -> Document:
    txt = resolve_transcript(path)
    try:
        transcript, files = load_transcript(txt)
    except UnicodeDecodeError as exc:
        raise DocumentError(f"{txt.name} сохранён не в UTF-8.") from exc
    if not transcript.entries:
        raise DocumentError(
            f"{txt.name}: нет реплик вида «[00:00:01] Имя: текст» "
            "или «[00:00:01.000 -> 00:00:04.500] текст»."
        )
    return Document(txt, files, transcript, _revision(txt.read_bytes()), load_data(data_path(txt)))


def find_audio(document: Document, hint: Path | str | None = None) -> Path | None:
    """Запись, из которой сделана расшифровка: рядом с ней или в папке выше."""
    if hint:
        path = Path(hint).expanduser().resolve()
        if not path.is_file():
            raise DocumentError(f"Файл не найден: {path}")
        return path
    found = guess_audio(document.files)
    if found:
        return found
    folder = document.path.parent
    if document.data and document.data.audio:
        for place in (folder, folder.parent):
            candidate = place / document.data.audio
            if candidate.is_file():
                return candidate
    for ext in AUDIO_EXTENSIONS:
        candidate = folder.parent / f"{document.files.stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


# ── Время и номера ───────────────────────────────────────────────────────────


def parse_time(value: float | int | str) -> float:
    """Секунды из 754, «754.5», «12:34» или «00:12:34.500»."""
    if isinstance(value, int | float):
        return float(value)
    parts = value.strip().replace(",", ".").split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        numbers = []
    if not numbers or len(numbers) > 3 or any(n < 0 for n in numbers):
        raise DocumentError(f"Не понимаю время {value!r}. Пример: 00:12:34 или 754.5")
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60 + number
    return seconds


def parse_numbers(value: Any, total: int) -> list[int]:
    """Номера реплик: 12, «12», «12-15», «12,14-16», [12, 14]. Возвращает индексы с нуля."""
    items = value if isinstance(value, list | tuple) else str(value).replace("–", "-").split(",")
    out: list[int] = []
    for item in items:
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", str(item))
        if not match:
            raise DocumentError(f"Не понимаю номер реплики {item!r}. Пример: 12 или 12-15")
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if not 1 <= first <= last <= total:
            raise DocumentError(f"Нет реплики {str(item).strip()}: в расшифровке 1–{total}.")
        out.extend(range(first - 1, last))
    return list(dict.fromkeys(out))


# ── Показ ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class View:
    """Реплики, подготовленные к показу."""

    lines: list[str]
    first: int
    last: int
    next: int | None
    shown: int


def legend(document: Document) -> str:
    tags = short_tags(document.streams)
    return ", ".join(f"{tag} = {model_title(name)}" for name, tag in tags.items())


def variants_of(document: Document, index: int, *, minor: bool = False) -> list[Variant]:
    entry = document.entries[index]
    return find_variants(
        entry.text, entry.start, document.end_of(index), document.streams, minor=minor
    )


def format_entry(document: Document, index: int, text: str | None = None) -> str:
    """«12 00:01:05 Клиент: текст»; знак ? — модели не сошлись при распознавании."""
    entry = document.entries[index]
    mark = "?" if index in document.transcript.flagged else ""
    speaker = f" {entry.speaker}:" if entry.speaker else ""
    body = entry.text if text is None else text
    return f"{index + 1}{mark} {format_clock(entry.start)}{speaker} {body}"


def view(
    document: Document,
    indexes: Sequence[int],
    *,
    variants: bool = False,
    only: str = "all",
    min_models: int = 2,
    minor: bool = False,
    max_chars: int = 20_000,
) -> View:
    """Строки реплик. only: all, disputed (другие модели услышали иное), flagged."""
    tags = short_tags(document.streams)
    lines: list[str] = []
    size = 0
    first = last = -1
    for position, index in enumerate(indexes):
        if only == "flagged" and index not in document.transcript.flagged:
            continue
        text = None
        if variants or only == "disputed":
            found = variants_of(document, index, minor=minor)
            if only == "disputed":
                found = [v for v in found if v.backing >= min_models]
                if not found:
                    continue
            if found:
                text = inline_variants(document.entries[index].text, found, tags)
        line = format_entry(document, index, text)
        if lines and size + len(line) > max_chars:
            return View(lines, first + 1, last + 1, indexes[position] + 1, len(lines))
        first = index if first < 0 else first
        last = index
        lines.append(line)
        size += len(line) + 1
    return View(lines, first + 1, last + 1, None, len(lines))


# ── Правки ───────────────────────────────────────────────────────────────────

# Операция → (обязательные поля, необязательные поля).
OPERATIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "text": (("n", "text"), ()),
    "replace": (("n", "find", "replace"), ("all",)),
    "speaker": (("n", "speaker"), ()),
    "split": (("n", "at"), ("speaker", "time")),
    "merge": (("n",), ()),
    "delete": (("n",), ()),
    "insert": (("after", "time", "text"), ("speaker",)),
    "rename": (("speaker", "to"), ("since", "until")),
}


@dataclass
class _Slot:
    """Исходная реплика и всё, во что её превратили правки."""

    entries: list[Entry]
    changed: bool = False
    # Новые реплики до и после этой.
    before: list[Entry] = field(default_factory=list)
    after: list[Entry] = field(default_factory=list)


@dataclass(frozen=True)
class EditResult:
    transcript: Transcript
    # Индексы изменённых и новых реплик в новой нумерации.
    changed: list[int]
    deleted: int
    renumbered: bool


def _find_once(text: str, needle: str) -> int:
    """Позиция needle; ошибка, если его нет или он встречается не один раз."""
    count = text.count(needle)
    if not needle:
        raise DocumentError("пустая строка поиска")
    if count != 1:
        reason = "не найдено" if not count else f"встречается {count} раза, уточните"
        raise DocumentError(f"«{needle}» {reason}. Текст реплики: «{text}»")
    return text.index(needle)


def word_time(document: Document, index: int, position: int) -> float:
    """Когда звучит слово, начинающееся с символа position: по словам модели или по длине."""
    entry = document.entries[index]
    end = document.end_of(index)
    before = len(entry.text[:position].split())
    tokens = entry.text.split()
    if document.data and before < len(tokens):
        heard = final_stream(document.data).between(entry.start - 1.0, end + 1.0)
        matcher = SequenceMatcher(
            None, [word_key(t) for t in tokens], [word_key(w.text) for w in heard], autojunk=False
        )
        for i, j, size in matcher.get_matching_blocks():
            if i <= before < i + size:
                return min(max(heard[j + before - i].start, entry.start), end)
    words = spread_words(entry.text, entry.start, end)
    return words[before].start if before < len(words) else end


def _check_shape(edit: Any) -> str:
    if not isinstance(edit, Mapping):
        raise DocumentError("правка должна быть объектом с полем op")
    op = str(edit.get("op", ""))
    if op not in OPERATIONS:
        raise DocumentError(f"неизвестная операция {op!r}; есть: {', '.join(OPERATIONS)}")
    required, optional = OPERATIONS[op]
    missing = [name for name in required if name not in edit]
    extra = [name for name in edit if name not in ("op", *required, *optional)]
    if missing:
        raise DocumentError(f"{op}: не хватает полей {', '.join(missing)}")
    if extra:
        raise DocumentError(f"{op}: лишние поля {', '.join(extra)}")
    return op


def _speaker_name(document: Document, value: Any) -> str:
    name = clean_text(str(value))
    if not document.transcript.with_speakers:
        raise DocumentError(
            "в расшифровке нет ролей: сначала разделите её по голосам (команда speakers)"
        )
    if not name or len(name) > 40 or ":" in name:
        raise DocumentError(f"имя говорящего {name!r}: до 40 символов, без двоеточия")
    return name


def _apply_one(document: Document, slots: list[_Slot], edit: Mapping[str, Any]) -> None:
    op = _check_shape(edit)
    if op == "rename":
        old = clean_text(str(edit["speaker"]))
        new = _speaker_name(document, edit["to"])
        since = parse_time(edit["since"]) if "since" in edit else 0.0
        until = parse_time(edit["until"]) if "until" in edit else float("inf")
        hit = False
        for slot in slots:
            for entry in slot.entries:
                if entry.speaker == old and since <= entry.start <= until:
                    entry.speaker, slot.changed, hit = new, True, True
        if not hit:
            names = ", ".join(dict.fromkeys(e.speaker for e in document.entries))
            raise DocumentError(f"реплик говорящего «{old}» в этом промежутке нет; есть: {names}")
        return
    if op == "insert":
        after = int(edit["after"])
        if not 0 <= after <= len(slots):
            raise DocumentError(f"insert: after от 0 до {len(slots)}")
        text = clean_text(str(edit["text"]))
        if not text:
            raise DocumentError("insert: пустой текст")
        if document.transcript.with_speakers:
            if "speaker" not in edit:
                raise DocumentError("insert: укажите speaker")
            speaker = _speaker_name(document, edit["speaker"])
        else:
            speaker = ""
        start = parse_time(edit["time"])
        end = (
            None
            if document.transcript.with_speakers
            else (start + max(1.0, SECONDS_PER_WORD * len(text.split())))
        )
        place = slots[after - 1].after if after else slots[0].before
        place.append(Entry(start, end, text, speaker))
        return

    numbers = parse_numbers(edit["n"], len(slots))
    if op == "merge":
        if len(numbers) < 2 or numbers != list(range(numbers[0], numbers[-1] + 1)):
            raise DocumentError("merge: укажите подряд идущие реплики, например 12-13")
        parts = [entry for i in numbers for entry in slots[i].entries]
        if not parts:
            raise DocumentError("merge: реплики уже удалены")
        first = parts[0]
        slots[numbers[0]].entries = [
            Entry(first.start, parts[-1].end, " ".join(p.text for p in parts), first.speaker)
        ]
        slots[numbers[0]].changed = True
        for i in numbers[1:]:
            slots[i].entries = []
        return
    if op == "delete":
        for i in numbers:
            slots[i].entries = []
        return
    if op == "speaker":
        name = _speaker_name(document, edit["speaker"])
        for i in numbers:
            for entry in slots[i].entries:
                entry.speaker = name
            slots[i].changed = True
        return

    if len(numbers) != 1:
        raise DocumentError(f"{op}: нужна одна реплика")
    index = numbers[0]
    slot = slots[index]
    if not slot.entries:
        raise DocumentError(f"реплика {index + 1} уже удалена")
    if op == "text":
        text = clean_text(str(edit["text"]))
        if not text:
            raise DocumentError("пустой текст: чтобы убрать реплику, используйте delete")
        if len(slot.entries) != 1:
            raise DocumentError(f"реплика {index + 1} уже разделена; правьте её через replace")
        slot.entries[0].text = text
    elif op == "replace":
        find, new = str(edit["find"]), str(edit["replace"])
        holders = [e for e in slot.entries if find and find in e.text]
        if edit.get("all") and holders:
            for entry in holders:
                entry.text = clean_text(entry.text.replace(find, new))
        else:
            joined = holders[0] if len(holders) == 1 else None
            _find_once(joined.text if joined else " ".join(e.text for e in slot.entries), find)
            assert joined is not None
            joined.text = clean_text(joined.text.replace(find, new, 1))
        slot.entries = [entry for entry in slot.entries if entry.text]
    else:  # split
        at = str(edit["at"])
        holders = [e for e in slot.entries if at and at in e.text]
        target = holders[0] if len(holders) == 1 else slot.entries[0]
        position = _find_once(target.text, at)
        if not target.text[:position].strip():
            raise DocumentError(f"split: «{at}» — самое начало реплики, делить нечего")
        original = document.entries[index].text
        if "time" in edit:
            start = parse_time(edit["time"])
        elif original.count(at) == 1:
            start = word_time(document, index, original.index(at))
        else:
            start = word_time(document, index, min(position, len(original)))
        speaker = _speaker_name(document, edit["speaker"]) if "speaker" in edit else target.speaker
        second = Entry(start, target.end, target.text[position:].strip(), speaker)
        target.text = target.text[:position].strip()
        if target.end is not None:
            target.end = start
        slot.entries.insert(slot.entries.index(target) + 1, second)
    slot.changed = True


def apply_edits(document: Document, edits: Sequence[Any]) -> EditResult:
    """Новый транскрипт со всеми правками; при любой ошибке не меняется ничего.

    Номера во всех операциях — из того текста, который был прочитан: вставки и удаления
    в том же списке их не сдвигают.
    """
    if not edits:
        raise DocumentError("Список правок пуст.")
    slots = [_Slot([replace(entry)]) for entry in document.entries]
    problems: list[str] = []
    for number, edit in enumerate(edits, 1):
        try:
            _apply_one(document, slots, edit)
        except (DocumentError, TypeError, ValueError) as exc:
            problems.append(f"правка {number}: {exc}")
    if problems:
        raise DocumentError("Ничего не изменено. " + "; ".join(problems))

    entries: list[Entry] = []
    changed: list[int] = []
    flagged: set[int] = set()
    deleted = 0
    for i, slot in enumerate(slots):
        if not slot.entries:
            deleted += 1
        for group, fresh in ((slot.before, True), (slot.entries, slot.changed), (slot.after, True)):
            for entry in group:
                if fresh:
                    changed.append(len(entries))
                elif i in document.transcript.flagged:
                    flagged.add(len(entries))
                entries.append(entry)
    if not entries:
        raise DocumentError("Ничего не изменено. После правок не осталось ни одной реплики.")
    for before, after in zip(entries, entries[1:], strict=False):
        if after.start < before.start - 0.001:
            raise DocumentError(
                "Ничего не изменено. Время идёт назад: "
                f"{format_clock(before.start)} «{before.text[:40]}», затем "
                f"{format_clock(after.start)} «{after.text[:40]}»."
            )
    transcript = replace(document.transcript, entries=entries, flagged=flagged)
    renumbered = len(entries) != len(document.entries) or deleted > 0
    return EditResult(transcript, changed, deleted, renumbered)


def unheard_words(document: Document, before: Transcript, index: int) -> list[str]:
    """Слова новой реплики, которых не было в тексте и не слышала ни одна модель рядом."""
    if not document.data:
        return []
    entry = document.entries[index]
    start, end = entry.start - 3.0, document.end_of(index) + 3.0
    known = {word_key(w.text) for w in final_stream(document.data).between(start, end)}
    for stream in document.streams.values():
        known |= {word_key(w.text) for w in stream.between(start, end)}
    for i, old in enumerate(before.entries):
        old_end = before.end_of(i)
        if old.start < end and (old_end is None or old_end > start):
            known |= {word_key(token) for token in old.text.split()}
    text = entry.text.replace(UNCLEAR, " ")
    return [t for t in text.split() if (key := word_key(t)) and key not in known]


# ── Копии и отмена ───────────────────────────────────────────────────────────


def _history_dir(txt: Path) -> Path:
    return txt.parent / HISTORY_DIR / txt.stem


def _companions(txt: Path) -> list[Path]:
    files = transcript_files(txt)
    paths = [files.txt, files.plain, files.srt, files.review, data_path(txt)]
    return [path for path in paths if path is not None and path.is_file()]


def backup(txt: Path, *, name: str = "") -> Path:
    """Копия расшифровки и соседних файлов. Возвращает папку копии."""
    root = _history_dir(txt)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = root / (f"{stamp}-{name}" if name else stamp)
    folder.mkdir(parents=True)
    for path in _companions(txt):
        shutil.copy2(path, folder / path.name)
    copies = sorted(p for p in root.iterdir() if p.is_dir())
    for old in copies[:-HISTORY_KEEP]:
        shutil.rmtree(old, ignore_errors=True)
    return folder


def undo(txt: Path) -> Path:
    """Возвращает последнюю копию; отменённая версия остаётся в папке undone."""
    root = _history_dir(txt)
    copies = sorted(p for p in root.glob("*") if p.is_dir() and p.name != "undone")
    if not copies:
        raise DocumentError(f"Для {txt.name} нет сохранённых копий.")
    last = copies[-1]
    undone = root / "undone"
    shutil.rmtree(undone, ignore_errors=True)
    undone.mkdir(parents=True)
    for path in _companions(txt):
        shutil.copy2(path, undone / path.name)
    for path in last.iterdir():
        shutil.copy2(path, txt.parent / path.name)
    shutil.rmtree(last)
    return txt


def save(document: Document, transcript: Transcript) -> list[Path]:
    """Копия прежних файлов, затем запись TXT и соседних plain/SRT."""
    if _revision(document.path.read_bytes()) != document.revision:
        raise DocumentError("Файл изменился, пока готовились правки. Прочитайте его заново.")
    backup(document.path)
    return save_transcript(transcript, document.files)


def edit_document(
    path: Path | str,
    edits: Sequence[Any],
    *,
    revision: str,
    dry_run: bool = False,
    on_saved: Callable[[list[Path]], None] | None = None,
) -> tuple[Document, EditResult, dict[int, list[str]]]:
    """Правит файл. Возвращает новый документ, итог и слова, которых не слышала модель."""
    document = open_document(path)
    if revision != document.revision:
        raise DocumentError(
            f"Ревизия {revision} устарела, сейчас {document.revision}: текст с тех пор "
            "изменился, номера реплик могли сдвинуться. Прочитайте его заново."
        )
    result = apply_edits(document, edits)
    if dry_run:
        edited = replace(document, transcript=result.transcript)
    else:
        written = save(document, result.transcript)
        if on_saved:
            on_saved(written)
        edited = open_document(document.path)
        edited.transcript.flagged = result.transcript.flagged
    unheard = {
        index: words
        for index in result.changed
        if (words := unheard_words(edited, document.transcript, index))
    }
    return edited, result, unheard
