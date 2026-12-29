"""Сверка документа, написанного по записи (отчёта, заключения), с самой расшифровкой.

Ищет то, что легко упустить при чтении: слова собеседника, которых нет в документе, и
наоборот — цитаты, числа и имена из документа, которых не было в записи. Находки — это
места для проверки, а не ошибки: пересказ своими словами сюда тоже попадает.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from a2t_lib.hypotheses import FILLERS
from a2t_lib.transcript_io import Entry
from a2t_lib.voting import word_key

STEM = 5
# Реплика считается отражённой, если в документе есть хотя бы такая доля её слов.
COVERED = 0.45
MIN_WORDS = 3
# Цитата считается найденной, если такая доля её слов звучит рядом в записи.
QUOTE_FOUND = 0.8
QUOTE_WINDOW = 3

_QUOTE_RE = re.compile(r"«([^«»]{8,}?)»|“([^“”]{8,}?)”|\"([^\"\n]{8,}?)\"")
_NAME_RE = re.compile(r"(?<![.!?…:»”\"\n(])\s([А-ЯЁ][а-яё]{2,})")
_NUMBER_RE = re.compile(r"(?<![\d.,:])\d{1,4}(?![\d:]|[.,]\d)")
# Те, кто ведёт беседу: их вопросы в документ обычно не переносят.
HOSTS = ("психолог", "терапевт", "ведущ", "интервьюер", "врач", "консультант", "специалист")
STOP = frozenset(
    "что как это так там тут вот его она они мне меня тебя тебе нас вас был была было были "
    "есть нет для при или если чтобы когда потом тоже только уже еще очень просто может "
    "можно надо нужно который которая которые потому".split()
)


def read_report(path: Path) -> str:
    """Текст документа: .docx вместе с таблицами, .txt или .md."""
    path = Path(path)
    if path.suffix.lower() != ".docx":
        return path.read_text(encoding="utf-8-sig")
    from docx import Document

    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts += [cell.text for cell in row.cells]
    return "\n".join(part for part in parts if part.strip())


def _stem(token: str) -> str:
    return word_key(token)[:STEM]


def _content(text: str) -> list[str]:
    """Основы значимых слов: без служебных и очень коротких."""
    out = []
    for token in text.split():
        key = word_key(token)
        if len(key) > 2 and key not in FILLERS and key not in STOP:
            out.append(key[:STEM])
    return out


@dataclass(frozen=True)
class Missing:
    index: int
    coverage: float


@dataclass(frozen=True)
class Quote:
    text: str
    coverage: float
    # Самое похожее место в записи.
    index: int
    absent: tuple[str, ...]


@dataclass(frozen=True)
class ReportCheck:
    missing: list[Missing]
    quotes: list[Quote]
    numbers: list[str]
    names: list[str]


def is_host(speaker: str) -> bool:
    return speaker.casefold().startswith(HOSTS)


def missing_replies(
    entries: Sequence[Entry], report: str, speakers: Sequence[str] = ()
) -> list[Missing]:
    """Реплики, слов которых почти нет в документе. speakers — чьи реплики проверять."""
    known = set(_content(report))
    out = []
    for index, entry in enumerate(entries):
        if entry.speaker not in speakers if speakers else is_host(entry.speaker):
            continue
        words = _content(entry.text)
        if len(set(words)) < MIN_WORDS:
            continue
        coverage = sum(word in known for word in words) / len(words)
        if coverage < COVERED:
            out.append(Missing(index, round(coverage, 2)))
    return out


def unsupported_quotes(entries: Sequence[Entry], report: str) -> list[Quote]:
    """Цитаты из документа, слов которых не было в записи рядом друг с другом."""
    stems = [{_stem(token) for token in entry.text.split()} for entry in entries]
    frequency = Counter(stem for group in stems for stem in group)
    out = []
    for match in _QUOTE_RE.finditer(report):
        text = next(group for group in match.groups() if group)
        # Пояснения в скобках добавил автор документа.
        tokens = [t for t in re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text).split() if word_key(t)]
        if len(tokens) < 3:
            continue

        def around(index: int) -> set[str]:
            return set().union(*stems[index : index + QUOTE_WINDOW])

        def score(index: int, words: Sequence[str] = tuple(tokens)) -> float:
            near = around(index)
            return sum(1 / frequency[s] for s in {_stem(w) for w in words} if s in near)

        best = max(range(len(entries)), key=score)
        near = around(best)
        absent = tuple(token for token in tokens if _stem(token) not in near)
        coverage = 1 - len(absent) / len(tokens)
        if coverage < QUOTE_FOUND:
            out.append(Quote(text, round(coverage, 2), best, absent))
    return out


def check_report(
    entries: Sequence[Entry], report: str, speakers: Sequence[str] = ()
) -> ReportCheck:
    spoken = " ".join(entry.text for entry in entries)
    stems = {_stem(token) for token in spoken.split()}
    roles = {_stem(token) for entry in entries for token in entry.speaker.split()}
    numbers = set(_NUMBER_RE.findall(spoken))
    return ReportCheck(
        missing_replies(entries, report, speakers),
        unsupported_quotes(entries, report),
        [n for n in dict.fromkeys(_NUMBER_RE.findall(report)) if n not in numbers],
        [
            name
            for name in dict.fromkeys(_NAME_RE.findall(report))
            if _stem(name) not in stems and _stem(name) not in roles
        ],
    )
