"""Пословное голосование гипотез и перенос таймкодов слов на исправленный текст.

Основа — гипотеза RNNT: у неё есть границы слов, нужные для разметки говорящих.
Место в ней меняется, только если за один и тот же другой вариант больше моделей, чем
за саму основу. Одиночное мнение (в том числе галлюцинация LLM-распознавателя) текст
не меняет, при равенстве голосов остаётся основа.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from a2t_lib.diarize import TimedWord

# Ширина слова, вставленного туда, где у основы нет паузы, секунды.
INSERTED_WORD_S = 0.08


def word_key(token: str) -> str:
    """Слово для сравнения: без регистра, «ё», знаков; пустое у чистой пунктуации."""
    return re.sub(r"[^а-яa-z0-9]+", "", token.casefold().replace("ё", "е"))


@dataclass(frozen=True)
class _Word:
    position: int  # индекс токена в исходном тексте
    key: str


def _words(tokens: Sequence[str]) -> list[_Word]:
    return [_Word(i, key) for i, token in enumerate(tokens) if (key := word_key(token))]


@dataclass(frozen=True)
class Edit:
    """Замена слов основы [start, end) на surface; start == end — вставка."""

    start: int
    end: int
    keys: tuple[str, ...]
    surface: tuple[str, ...]


def _edits(base: list[_Word], other_tokens: Sequence[str]) -> dict[tuple[int, int], Edit]:
    other = _words(other_tokens)
    matcher = SequenceMatcher(None, [w.key for w in base], [w.key for w in other], autojunk=False)
    edits: dict[tuple[int, int], Edit] = {}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        surface: tuple[str, ...] = ()
        if j2 > j1:
            surface = tuple(other_tokens[other[j1].position : other[j2 - 1].position + 1])
        edits[(i1, i2)] = Edit(i1, i2, tuple(w.key for w in other[j1:j2]), surface)
    return edits


@dataclass(frozen=True)
class VoteResult:
    text: str
    # (было, стало) по каждому принятому исправлению — для журнала.
    changes: tuple[tuple[str, str], ...] = ()


def _majority(hypotheses: Sequence[dict[tuple[int, int], Edit]]) -> list[Edit]:
    """Правки, за которые больше моделей, чем за текст основы в том же месте."""
    supporters: dict[tuple[int, int, tuple[str, ...]], list[Edit]] = {}
    for edits in hypotheses:
        for edit in edits.values():
            supporters.setdefault((edit.start, edit.end, edit.keys), []).append(edit)

    def touches(edit: Edit, start: int, end: int) -> bool:
        # Вставка занимает место перед словом, поэтому считается отрезком в одно слово.
        return edit.start < max(end, start + 1) and max(edit.end, edit.start + 1) > start

    accepted: list[Edit] = []
    for (start, end, _keys), same in sorted(supporters.items(), key=lambda x: -len(x[1])):
        agree = sum(
            not any(touches(edit, start, end) for edit in edits.values()) for edits in hypotheses
        )
        clash = any(edit.start < end and start < edit.end for edit in accepted)
        if len(same) > 1 + agree and not clash:
            accepted.append(same[0])
    return accepted


def vote_text(primary: str, *others: str) -> VoteResult:
    """Исправляет основу там, где большинство моделей услышало одно и то же другое."""
    tokens = primary.split()
    base = _words(tokens)
    # Промолчавшая модель не голосует: тишина не повод удалять услышанное другими.
    heard = [other.split() for other in others if other.strip()]
    if not base or len(heard) < 2:
        return VoteResult(primary)
    accepted = _majority([_edits(base, other) for other in heard])
    if not accepted:
        return VoteResult(primary)
    out = list(tokens)
    changes: list[tuple[str, str]] = []
    # С конца, чтобы позиции токенов ещё не сдвинутых мест оставались верными.
    for edit in sorted(accepted, key=lambda e: (e.start, e.end), reverse=True):
        if edit.start == edit.end:
            at = base[edit.start].position if edit.start < len(base) else len(tokens)
            out[at:at] = edit.surface
            old = ""
        else:
            first = base[edit.start].position
            last = base[edit.end - 1].position
            old = " ".join(tokens[first : last + 1])
            surface = restyle(tokens[first : last + 1], edit.surface)
            out[first : last + 1] = surface
            changes.append((old, " ".join(surface)))
            continue
        changes.append((old, " ".join(edit.surface)))
    changes.reverse()
    return VoteResult(" ".join(out), tuple(changes))


def restyle(old: Sequence[str], new: Sequence[str]) -> tuple[str, ...]:
    """Замена наследует заглавную букву и конечную пунктуацию основы.

    CTC и Qwen ставят знаки иначе, чем RNNT; без этого исправление слова «купили.» →
    «купила» съело бы точку, по которой режутся фразы при разметке говорящих.
    """
    out = list(new)
    if not out or not old:
        return tuple(out)
    if old[0][:1].isupper() and out[0][:1].islower():
        out[0] = out[0][:1].upper() + out[0][1:]
    tail = re.search(r"[^\wа-яё]+$", old[-1], flags=re.IGNORECASE)
    if tail and not re.search(r"[^\wа-яё]$", out[-1], flags=re.IGNORECASE):
        out[-1] += tail.group(0)
    return tuple(out)


def _align_key(token: str) -> str:
    # Здесь тире и прочая пунктуация тоже сопоставляются: у них есть свои таймкоды.
    return word_key(token) or token


def retarget_words(words: Sequence[TimedWord], text: str) -> tuple[TimedWord, ...]:
    """Таймкоды для нового текста по словам старой гипотезы.

    Совпавшие слова сохраняют свои границы, заменённые делят интервал заменённых,
    вставленные занимают паузу между соседями.
    """
    tokens = text.split()
    if not words or not tokens:
        return ()
    old = list(words)
    matcher = SequenceMatcher(
        None, [_align_key(w.text) for w in old], [_align_key(t) for t in tokens], autojunk=False
    )
    out: list[TimedWord] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        new = tokens[j1:j2]
        if tag == "equal":
            out.extend(TimedWord(t, w.start, w.end) for t, w in zip(new, old[i1:i2], strict=True))
            continue
        if not new:
            continue
        if tag == "replace":
            start, end = old[i1].start, old[i2 - 1].end
        else:  # insert
            start = old[i1 - 1].end if i1 > 0 else old[0].start
            end = old[i1].start if i1 < len(old) else old[-1].end
            if end - start < INSERTED_WORD_S * len(new):
                middle = (start + end) / 2
                half = INSERTED_WORD_S * len(new) / 2
                start, end = middle - half, middle + half
        step = (end - start) / len(new)
        out.extend(
            TimedWord(t, start + k * step, start + (k + 1) * step) for k, t in enumerate(new)
        )
    return tuple(out)
