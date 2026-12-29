"""Обучающие пары «фрагмент аудио → вычитанный текст» для дообучения GigaAM.

Таймкоды берутся из SRT высокоточного режима (фрагменты до ~22 с с точными границами),
текст — из вычитанной расшифровки. Вычитанный текст сопоставляется со словами SRT;
фрагмент попадает в набор, только если обе его границы однозначно ложатся на слова
вычитки, текст достаточно похож на распознанный и в нём нет пометок вроде [неразборчиво].
"""

from __future__ import annotations

import re
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from a2t_lib.voting import word_key

SAMPLE_RATE = 16_000
# GigaAM обучается на фрагментах до 20–25 с; совсем короткие почти ничему не учат.
MIN_SECONDS = 1.0
MAX_SECONDS = 25.0
# Ниже этого сходства с распознанным текст скорее съехал на соседний фрагмент.
MIN_SIMILARITY = 0.6
UNCLEAR = "⟨?⟩"

_SRT_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{3})\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d{3})")
# «Спикер 1: », «Психолог: », «Бабушка Оли: » в начале реплики.
_SPEAKER = re.compile(r"^\s*[A-ZА-ЯЁ][\w.()-]*(?:\s+[\w.()-]+){0,5}:\s+")
_PARAGRAPH_TIME = re.compile(r"^\s*\[\d{1,2}:\d\d(?::\d\d)?(?:[.,]\d+)?\]\s*")
_BRACKETS = re.compile(r"\[[^\]]*\]")


@dataclass(frozen=True)
class SrtCue:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TrainingPair:
    start: float
    end: float
    text: str
    recognised: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def _seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_srt(text: str) -> list[SrtCue]:
    cues: list[SrtCue] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
        lines = block.strip().splitlines()
        for k, line in enumerate(lines):
            match = _SRT_TIME.search(line)
            if match:
                body = " ".join(lines[k + 1 :]).strip()
                body = _SPEAKER.sub("", body)
                g = match.groups()
                cues.append(SrtCue(_seconds(*g[:4]), _seconds(*g[4:]), body))
                break
    return cues


def proofread_tokens(text: str) -> list[str]:
    """Слова вычитки без заголовков, таймкодов абзацев, имён говорящих и пометок."""
    tokens: list[str] = []
    for line in text.replace("\r\n", "\n").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        # Имя говорящего снимается только после таймкода абзаца: «Ну: …» в тексте не трогаем.
        stamped = _PARAGRAPH_TIME.match(line)
        if stamped:
            line = _SPEAKER.sub("", line[stamped.end() :])
        line = _BRACKETS.sub(f" {UNCLEAR} ", line)
        tokens.extend(line.split())
    return tokens


def _matched(old: Sequence[str], new: Sequence[str]) -> list[int | None]:
    """Для каждого слова распознавания — индекс того же слова в вычитке или None."""
    old_keys = [word_key(t) or t for t in old]
    new_keys = [word_key(t) or t for t in new]
    out: list[int | None] = [None] * len(old)
    matcher = SequenceMatcher(None, old_keys, new_keys, autojunk=False)
    for block in matcher.get_matching_blocks():
        for t in range(block.size):
            out[block.a + t] = block.b + t
    return out


def build_pairs(
    cues: Sequence[SrtCue],
    proofread: Sequence[str],
    *,
    min_similarity: float = MIN_SIMILARITY,
) -> list[TrainingPair]:
    old: list[str] = []
    ranges: list[tuple[int, int]] = []
    for cue in cues:
        start = len(old)
        old.extend(cue.text.split())
        ranges.append((start, len(old)))
    matched = _matched(old, proofread)

    def boundary(k: int) -> int | None:
        """Индекс в вычитке, с которого начинается слово k; None — граница неоднозначна."""
        before = matched[k - 1] if k > 0 else None
        after = matched[k] if k < len(old) else None
        if k == 0:
            return after
        if k == len(old):
            return None if before is None else before + 1
        if before is None or after is None or after != before + 1:
            return None
        return after

    pairs: list[TrainingPair] = []
    for cue, (a, b) in zip(cues, ranges, strict=True):
        if b == a or not MIN_SECONDS <= cue.end - cue.start <= MAX_SECONDS:
            continue
        left, right = boundary(a), boundary(b)
        if left is None or right is None or right <= left:
            continue
        target = list(proofread[left:right])
        if UNCLEAR in target:
            continue
        text = " ".join(target)
        recognised = " ".join(old[a:b])
        similarity = SequenceMatcher(
            None, [word_key(t) for t in old[a:b]], [word_key(t) for t in target], autojunk=False
        ).ratio()
        if similarity < min_similarity:
            continue
        pairs.append(TrainingPair(cue.start, cue.end, text, recognised))
    return pairs


def write_wav(path: Path, samples: Any) -> None:
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def export_pairs(
    audio_path: Path, pairs: Sequence[TrainingPair], out_dir: Path, prefix: str
) -> list[tuple[str, float, str]]:
    """Режет аудио на фрагменты; возвращает строки манифеста (путь, длительность, текст)."""
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
    rows: list[tuple[str, float, str]] = []
    for i, pair in enumerate(pairs):
        part = audio[round(pair.start * SAMPLE_RATE) : round(pair.end * SAMPLE_RATE)]
        relative = f"audio/{prefix}_{i:05d}.wav"
        write_wav(out_dir / relative, part)
        rows.append((relative, round(len(part) / SAMPLE_RATE, 3), pair.text))
    return rows


def write_manifest(path: Path, rows: Sequence[tuple[str, float, str]]) -> None:
    """TSV в формате train_utils GigaAM: path, duration, transcription."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["path\tduration\ttranscription"]
    lines += [f"{p}\t{d}\t{t.replace(chr(9), ' ')}" for p, d, t in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> list[tuple[Path, float, str]]:
    rows: list[tuple[Path, float, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        p, d, t = line.split("\t", 2)
        rows.append((path.parent / p, float(d), t))
    return rows


def word_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """WER по словам без регистра и пунктуации."""
    errors = total = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        ref = [k for k in map(word_key, reference.split()) if k]
        hyp = [k for k in map(word_key, hypothesis.split()) if k]
        previous = list(range(len(hyp) + 1))
        for i, r in enumerate(ref, 1):
            current = [i] + [0] * len(hyp)
            for j, h in enumerate(hyp, 1):
                current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h))
            previous = current
        errors += previous[-1]
        total += len(ref)
    return errors / total if total else 0.0
