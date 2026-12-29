"""Что услышала каждая модель: данные прогона для проверки и правки готового текста.

Рядом с расшифровкой лежит *.data.json: гипотезы всех моделей, время слов и реплики по
голосам. По этим данным видно, где модели услышали разное и не пропала ли реплика при
правке, — без повторного запуска распознавания. Модуль чистый: ни моделей, ни PyTorch.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from a2t_lib.diarize import SpeakerTurn, TimedWord
from a2t_lib.engine import _write_text
from a2t_lib.voting import restyle, retarget_words, word_key

SCHEMA = 1
# Чьи тексты лежат в каждом фрагменте. Голосов бывает от нуля до двух.
VOTER_ROLES = ("third", "fourth")
TEXT_ROLES = ("primary", "verify", *VOTER_ROLES)
DATA_SUFFIX = ".data.json"
# Запас вокруг реплики: время слов у моделей расходится на доли секунды.
WINDOW_PAD_S = 1.5
EDGE_PAD_S = 0.35
# Слова, разница в которых не меняет смысла: в списке расхождений они только мешают.
FILLERS = frozenset("а ага э эм да и м мм ммм ну вот так там угу хм это как бы".split())
# Реплика считается потерянной, если пропало подряд столько значимых слов.
LOST_MIN_WORDS = 3
LOST_WINDOW_S = 12.0
STEM_LETTERS = 5


@dataclass
class RunData:
    """Содержимое *.data.json."""

    audio: str = ""
    # Роль → модель: TEXT_ROLES и arbiter.
    models: dict[str, str] = field(default_factory=dict)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    turns: list[SpeakerTurn] = field(default_factory=list)
    diarizer: str = ""
    # Полные проходы других моделей: имя → [{start, end, text}].
    opinions: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    created: str = ""

    @property
    def end(self) -> float:
        """Где кончилась речь, по данным всех моделей."""
        parts = [self.chunks, *self.opinions.values()]
        return max((float(item["end"]) for part in parts for item in part), default=0.0)


def data_path(txt_path: Path) -> Path:
    """«сессия_high_accuracy.txt» → «сессия_high_accuracy.data.json»."""
    txt_path = Path(txt_path)
    return txt_path.with_name(txt_path.stem + DATA_SUFFIX)


def build_data(
    audio_path: Path,
    *,
    models: Mapping[str, str],
    chunks: Iterable[dict[str, Any]],
    turns: Iterable[SpeakerTurn] = (),
    diarizer: str = "",
) -> RunData:
    return RunData(
        audio=Path(audio_path).name,
        models={role: name for role, name in models.items() if name},
        chunks=list(chunks),
        turns=list(turns),
        diarizer=diarizer,
        created=datetime.now().isoformat(timespec="seconds"),
    )


def save_data(path: Path, data: RunData) -> Path:
    payload = {
        "schema": SCHEMA,
        "created": data.created,
        "audio": data.audio,
        "models": data.models,
        "diarizer": data.diarizer,
        "chunks": data.chunks,
        "turns": [[round(t.start, 3), round(t.end, 3), t.speaker] for t in data.turns],
        "opinions": data.opinions,
    }
    _write_text(Path(path), json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return Path(path)


def load_data(path: Path) -> RunData | None:
    """Данные прогона или None, если файла нет или он от другой версии."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        return None
    return RunData(
        audio=str(raw.get("audio", "")),
        models=dict(raw.get("models") or {}),
        chunks=list(raw.get("chunks") or []),
        turns=[SpeakerTurn(float(a), float(b), str(s)) for a, b, s in raw.get("turns") or []],
        diarizer=str(raw.get("diarizer", "")),
        opinions=dict(raw.get("opinions") or {}),
        created=str(raw.get("created", "")),
    )


# ── Слова со временем ────────────────────────────────────────────────────────


def spread_words(text: str, start: float, end: float) -> list[TimedWord]:
    """Слова без своих таймкодов: делят отрезок пропорционально длине."""
    tokens = text.split()
    if not tokens:
        return []
    weights = [len(token) + 1 for token in tokens]
    step = max(0.0, end - start) / sum(weights)
    out: list[TimedWord] = []
    position = start
    for token, weight in zip(tokens, weights, strict=True):
        out.append(TimedWord(token, position, position + weight * step))
        position += weight * step
    return out


class Stream:
    """Слова одной модели за всю запись, упорядоченные по времени."""

    def __init__(self, words: Iterable[TimedWord]) -> None:
        self.words = sorted(words, key=lambda w: w.start)
        self._starts = [w.start for w in self.words]
        self._longest = max((w.end - w.start for w in self.words), default=0.0)

    def between(self, start: float, end: float) -> list[TimedWord]:
        """Слова, которые звучат внутри отрезка хотя бы частично."""
        first = bisect_left(self._starts, start - self._longest)
        last = bisect_left(self._starts, end)
        return [w for w in self.words[first:last] if w.end > start]


def _chunk_words(chunk: Mapping[str, Any]) -> list[TimedWord]:
    words = [TimedWord(str(t), float(a), float(b)) for t, a, b in chunk.get("words") or []]
    return words or spread_words(
        str(chunk.get("final") or chunk.get("primary") or ""),
        float(chunk["start"]),
        float(chunk["end"]),
    )


def final_stream(data: RunData) -> Stream:
    """Итог распознавания до правок человека."""
    return Stream(word for chunk in data.chunks for word in _chunk_words(chunk))


def model_streams(data: RunData) -> dict[str, Stream]:
    """Что услышала каждая модель, кроме итога: имя модели → слова со временем."""
    words: dict[str, list[TimedWord]] = {}
    for chunk in data.chunks:
        timed = _chunk_words(chunk)
        for role in TEXT_ROLES:
            text = str(chunk.get(role) or "")
            name = data.models.get(role, "")
            # Основная модель совпадает с итогом, если голосование ничего не меняло.
            if not text or not name or (role == "primary" and text == chunk.get("final")):
                continue
            own = list(retarget_words(timed, text)) or spread_words(
                text, float(chunk["start"]), float(chunk["end"])
            )
            words.setdefault(name, []).extend(own)
    for name, segments in data.opinions.items():
        for segment in segments:
            words.setdefault(name, []).extend(
                spread_words(str(segment["text"]), float(segment["start"]), float(segment["end"]))
            )
    return {name: Stream(items) for name, items in words.items()}


def short_tags(names: Iterable[str]) -> dict[str, str]:
    """Короткие метки моделей для компактного вывода: {имя: метка}."""
    known = {
        "v3_e2e_rnnt": "R3",
        "v3_e2e_ctc": "C3",
        "v4_rnnt": "R4",
        "v4_ctc": "C4",
        "multilingual_v2_rnnt": "M2",
        "multilingual_large_ctc": "M1",
        "large-v3": "W",
        "large-v3-turbo": "WT",
    }
    out: dict[str, str] = {}
    for name in names:
        tag = known.get(name) or ("Q" if name.startswith("Qwen/") else "")
        if not tag or tag in out.values():
            tag = f"X{len(out) + 1}"
        out[name] = tag
    return out


# ── Расхождения ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Variant:
    """Место, где другие модели услышали не то, что стоит в тексте."""

    # Токены текста [first, last): first == last — в тексте слова нет.
    first: int
    last: int
    said: str
    # Модель → её слова на этом месте («» — ничего не услышала).
    heard: dict[str, str]
    # Сколько моделей согласны с текстом.
    support: int = 0

    @property
    def backing(self) -> int:
        """Сколько моделей сошлось на одном и том же другом варианте."""
        keys = [_joined(text.split()) for text in self.heard.values()]
        return max((keys.count(key) for key in keys), default=0)


def _joined(tokens: Iterable[str], *, skip_fillers: bool = False) -> str:
    keys = (word_key(token) for token in tokens)
    return "".join(k for k in keys if k and not (skip_fillers and k in FILLERS))


@dataclass(frozen=True)
class _Span:
    first: int
    last: int
    words: tuple[str, ...]


def _model_spans(
    base: Sequence[str], words: Sequence[TimedWord], start: float, end: float
) -> list[_Span] | None:
    """Отличия модели от реплики в номерах слов реплики; None — модель тут молчала.

    В окно попадают слова соседних реплик. По краям они отбрасываются: лишнее в начале и
    в конце считается чужим, если не звучит внутри самой реплики.
    """
    other = [w for w in words if word_key(w.text)]
    if not other:
        return None

    def inside(word: TimedWord) -> bool:
        middle = (word.start + word.end) / 2
        return start - EDGE_PAD_S <= middle <= end + EDGE_PAD_S

    codes = SequenceMatcher(
        None, base, [word_key(w.text) for w in other], autojunk=False
    ).get_opcodes()
    spans: list[_Span] = []
    for tag, i1, i2, j1, j2 in codes:
        if tag == "equal":
            continue
        heard = other[j1:j2]
        if i1 == 0 or i2 == len(base):
            heard = [w for w in heard if inside(w)]
            if tag == "insert":
                continue
        spans.append(_Span(i1, i2, tuple(w.text for w in heard)))
    return spans


def find_variants(
    text: str,
    start: float,
    end: float,
    streams: Mapping[str, Stream],
    *,
    minor: bool = False,
) -> list[Variant]:
    """Расхождения других моделей с репликой; minor=False скрывает «ну», «вот», «угу»."""
    tokens = text.split()
    positions = [i for i, token in enumerate(tokens) if word_key(token)]
    base = [word_key(tokens[i]) for i in positions]
    if not base:
        return []
    by_model: dict[str, list[_Span]] = {}
    for name, stream in streams.items():
        window = stream.between(start - WINDOW_PAD_S, end + WINDOW_PAD_S)
        spans = _model_spans(base, window, start, end)
        if spans is not None:
            by_model[name] = spans

    # Пересекающиеся места разных моделей сводятся в одно.
    groups: list[list[int]] = []
    for first, last in sorted({(s.first, s.last) for spans in by_model.values() for s in spans}):
        if groups and first <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], last)
        else:
            groups.append([first, last])

    def rendition(spans: Sequence[_Span], first: int, last: int) -> list[str]:
        out: list[str] = []
        position = first
        for span in spans:
            if span.first < first or span.last > last:
                continue
            out += [tokens[positions[i]] for i in range(position, span.first)]
            out += span.words
            position = span.last
        return out + [tokens[positions[i]] for i in range(position, last)]

    variants: list[Variant] = []
    for first, last in groups:
        token_first = positions[first] if first < len(positions) else len(tokens)
        token_last = positions[last - 1] + 1 if last > first else token_first
        said = tokens[token_first:token_last]
        heard: dict[str, str] = {}
        support = 0
        for name, spans in by_model.items():
            words = rendition(spans, first, last)
            same = _joined(words, skip_fillers=not minor) == _joined(said, skip_fillers=not minor)
            if same:
                support += 1
            else:
                heard[name] = " ".join(words)
        if heard:
            variants.append(Variant(token_first, token_last, " ".join(said), heard, support))
    return variants


def take_variant(text: str, variant: Variant, heard: str) -> str:
    """Реплика, где на спорном месте стоит услышанное другой моделью."""
    tokens = text.split()
    new = restyle(tokens[variant.first : variant.last], heard.split())
    return " ".join([*tokens[: variant.first], *new, *tokens[variant.last :]])


def inline_variants(text: str, variants: Sequence[Variant], tags: Mapping[str, str]) -> str:
    """Реплика с расхождениями прямо в тексте: «я был {дома|C3 M2: там} вчера»."""
    tokens = text.split()
    out: list[str] = []
    position = 0
    for variant in sorted(variants, key=lambda v: (v.first, v.last)):
        out += tokens[position : variant.first]
        by_text: dict[str, list[str]] = {}
        shown: dict[str, str] = {}
        for name, heard in variant.heard.items():
            key = _joined(heard.split())
            by_text.setdefault(key, []).append(tags.get(name, name))
            shown.setdefault(key, heard or "—")
        options = "; ".join(f"{' '.join(names)}: {shown[k]}" for k, names in by_text.items())
        out.append(f"{{{variant.said or '+'}|{options}}}")
        position = max(position, variant.last)
    return " ".join(out + tokens[position:])


# ── Потерянные реплики ───────────────────────────────────────────────────────


def _stem(token: str) -> str:
    return word_key(token)[:STEM_LETTERS]


@dataclass(frozen=True)
class LostPhrase:
    start: float
    end: float
    text: str
    models: tuple[str, ...]


def lost_phrases(
    edited: Stream,
    sources: Mapping[str, Stream],
    *,
    min_words: int = LOST_MIN_WORDS,
    window: float = LOST_WINDOW_S,
) -> list[LostPhrase]:
    """Фразы, которые слышали модели, но которых нет рядом в готовом тексте.

    Сравниваются начала слов: исправленное окончание потерей не считается.
    """
    by_stem: dict[str, list[float]] = {}
    for word in edited.words:
        by_stem.setdefault(_stem(word.text), []).append(word.start)
    for times in by_stem.values():
        times.sort()

    def present(word: TimedWord) -> bool:
        times = by_stem.get(_stem(word.text), [])
        at = bisect_left(times, word.start - window)
        return at < len(times) and times[at] <= word.end + window

    found: list[LostPhrase] = []
    for name, stream in sources.items():
        run: list[TimedWord] = []
        words = [w for w in stream.words if (key := word_key(w.text)) and key not in FILLERS]
        for word in [*words, None]:
            if (
                word is not None
                and not present(word)
                and (not run or word.start - run[-1].end < window / 2)
            ):
                run.append(word)
                continue
            if len(run) >= min_words:
                between = stream.between(run[0].start, run[-1].end)
                text = " ".join(w.text for w in between)
                found.append(LostPhrase(run[0].start, run[-1].end, text, (name,)))
            run = [word] if word is not None and not present(word) else []
    return _merge_lost(found)


def _merge_lost(found: Sequence[LostPhrase]) -> list[LostPhrase]:
    """Одно и то же место от разных моделей — одна строка; текст берётся самый длинный."""
    out: list[LostPhrase] = []
    for item in sorted(found, key=lambda p: p.start):
        if out and item.start < out[-1].end:
            last = out[-1]
            longest = max((last, item), key=lambda p: len(p.text))
            names = tuple(dict.fromkeys((*last.models, *item.models)))
            out[-1] = LostPhrase(
                min(last.start, item.start), max(last.end, item.end), longest.text, names
            )
        else:
            out.append(item)
    return out
