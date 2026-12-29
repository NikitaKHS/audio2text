"""Высокоточная русская транскрибация: несколько моделей GigaAM проверяют друг друга.

Основная модель пишет текст, проверочная слушает те же куски заново. По желанию
добавляются третья модель для пословного голосования «2 из 3» и локальная LLM,
выбирающая вариант в оставшихся спорных местах. Список моделей — в a2t_lib.models.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from a2t_lib.diarize import (
    DiarizationOptions,
    SpeakerTurn,
    TimedWord,
    diarization_turns,
    diarize_audio,
    render_with_speakers,
    resolve_engine,
    split_by_speaker,
)
from a2t_lib.dictionary import Replacement, apply_dictionary, load_dictionary
from a2t_lib.engine import _write_text
from a2t_lib.hypotheses import (
    TEXT_ROLES,
    VOTER_ROLES,
    build_data,
    data_path,
    load_data,
    save_data,
)
from a2t_lib.models import VERIFY, VOTER, ensure_model, find_model, models_for
from a2t_lib.postprocess import (
    Segment,
    is_junk,
    segments_to_plain,
    segments_to_srt,
    segments_to_txt,
)
from a2t_lib.timestamps import format_ts
from a2t_lib.voting import retarget_words, vote_text

DEFAULT_PRIMARY_MODEL = "v3_e2e_rnnt"
DEFAULT_VERIFY_MODEL = "v3_e2e_ctc"
# Фрагментов за один проход модели на GPU. Фрагменты до 22 с, так что 8 штук
# в fp16 занимают единицы гигабайт; при нехватке памяти размер делится пополам.
CUDA_BATCH_SIZE = 8
# Запас вокруг границ слов: начало/конец слова по кадрам RNNT чуть «съедает» звук.
WORD_BOUND_PAD = 0.15
# RNNT иногда возвращает пустоту на коротком фрагменте в пакете («Когда?», «Вчера.»),
# хотя CTC его слышит. Повтор по одному с запасом тишины по краям возвращает большую часть.
EMPTY_RETRY_PAD = 0.3

# GigaAM-v4 и Multilingual-v2 выдают два варианта текста: raw (строчными, без знаков)
# и e2e (с пунктуацией и цифрами). Нужен e2e: v3 пишет так же, иначе голосование
# принимало бы разную запись чисел за разные слова.
TEXT_HEAD = "e2e"
# Короче этого GigaAM не слушает: v4 считает спектр без запаса по краям.
MIN_SAMPLES = 4_000

VERIFY_MODELS: dict[str, str] = {m.id: m.title for m in models_for(VERIFY)}
VOTER_MODELS: dict[str, str] = {m.id: m.title for m in models_for(VOTER)}


def accuracy_installed() -> bool:
    """Быстрая проверка optional-режима без тяжёлого импорта PyTorch."""
    from importlib.util import find_spec

    return find_spec("gigaam") is not None and find_spec("torch") is not None


@dataclass(frozen=True)
class SpeechChunk:
    index: int
    start_sample: int
    end_sample: int
    sample_rate: int = 16_000

    @property
    def start(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end(self) -> float:
        return self.end_sample / self.sample_rate


@dataclass(frozen=True)
class ChunkText:
    text: str
    # Начало первого и конец последнего слова, секунды от начала фрагмента.
    speech_start: float | None = None
    speech_end: float | None = None
    # Слова с границами, секунды от начала фрагмента: (текст, начало, конец).
    words: tuple[tuple[str, float, float], ...] = ()


@dataclass(frozen=True)
class AccuracyRow:
    chunk: SpeechChunk
    primary_text: str
    verify_text: str
    # Абсолютные границы речи по словам GigaAM (нет в старых контрольных точках).
    speech_start: float | None = None
    speech_end: float | None = None
    # Абсолютные границы слов основного декодера — для разметки говорящих по словам.
    words: tuple[TimedWord, ...] = ()
    # Гипотезы остальных голосов, в порядке voter_names.
    voter_texts: tuple[str, ...] = ()
    # Текст RNNT до голосования и LLM-сверки; пусто, если он не менялся.
    original_text: str = ""
    # Чей вариант выбрала LLM в спорном месте ("?" — ответ не разобран).
    arbiter_choice: str = ""

    @property
    def agreement(self) -> float:
        return text_agreement(self.primary_text, self.verify_text)

    def confirmed(self, threshold: float) -> bool:
        """Итог подтверждён хотя бы одной независимой моделью."""
        return self.agreement >= threshold or any(
            text and text_agreement(self.primary_text, text) >= threshold
            for text in self.voter_texts
        )

    @property
    def bounds(self) -> tuple[float, float]:
        """Границы сегмента по словам GigaAM, если они есть, иначе по VAD-фрагменту."""
        if self.speech_start is None or self.speech_end is None:
            return self.chunk.start, self.chunk.end
        start = max(self.chunk.start, self.speech_start - WORD_BOUND_PAD)
        end = min(self.chunk.end, self.speech_end + WORD_BOUND_PAD)
        if end <= start:
            return self.chunk.start, self.chunk.end
        return start, end


@dataclass(frozen=True)
class ManualCorrection:
    start: float
    end: float
    find: str
    replace: str
    note: str = ""


def _normalise_for_comparison(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    return re.sub(r"[^а-яa-z0-9]+", " ", text).strip()


def text_agreement(left: str, right: str) -> float:
    """Сходство двух независимых гипотез от 0 до 1."""
    left_norm = _normalise_for_comparison(left)
    right_norm = _normalise_for_comparison(right)
    if not left_norm and not right_norm:
        return 1.0
    if not left_norm or not right_norm:
        return 0.0
    return SequenceMatcher(None, left_norm, right_norm, autojunk=False).ratio()


VAD_FRAME = 512
# Silero хранит состояние через весь файл и на длинной записи «привыкает» к громкому
# голосу: тихие ответы собеседника получают вероятность речи около нуля, и на длинной
# записи терялось до трети речи. Независимые окна сбрасывают состояние.
VAD_WINDOW_S = 30.0
CHUNK_MIN_S = 6.0
CHUNK_MAX_S = 22.0
# Кусок выбрасывается, только если VAD нигде в нём не видит даже намёка на речь.
SILENT_CHUNK_MAX_PROB = 0.1
# Сглаживание перед поиском паузы: ~0.2 с, чтобы резать в паузе, а не между слогами.
PAUSE_SMOOTH_FRAMES = 7


def vad_probabilities(audio: Any, *, sample_rate: int = 16_000) -> Any:
    """Вероятность речи на кадр 32 мс; Silero запускается заново на каждом окне."""
    import numpy as np
    from faster_whisper.vad import get_vad_model

    model = get_vad_model()
    window = int(VAD_WINDOW_S * sample_rate) // VAD_FRAME * VAD_FRAME
    parts = []
    for start in range(0, len(audio), window):
        piece = np.asarray(audio[start : start + window], dtype=np.float32)
        piece = np.pad(piece, (0, (-len(piece)) % VAD_FRAME))
        parts.append(np.asarray(model(piece)).reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def plan_chunks(
    probs: Any,
    total_samples: int,
    *,
    sample_rate: int = 16_000,
    min_s: float = CHUNK_MIN_S,
    max_s: float = CHUNK_MAX_S,
) -> list[SpeechChunk]:
    """Покрывает всю запись кусками min_s..max_s, разрезая в самых тихих паузах.

    VAD здесь только выбирает места разреза и отсеивает чистую тишину: решать, есть ли
    в куске речь, доверено распознавателю, иначе тихие реплики пропадают.
    """
    import numpy as np

    probs = np.asarray(probs, dtype=np.float32)
    kernel = np.ones(PAUSE_SMOOTH_FRAMES, dtype=np.float32) / PAUSE_SMOOTH_FRAMES
    smooth = np.convolve(probs, kernel, mode="same") if len(probs) else probs
    min_len = int(min_s * sample_rate)
    max_len = int(max_s * sample_rate)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < total_samples:
        if total_samples - start <= max_len:
            end = total_samples
        else:
            lo = (start + min_len) // VAD_FRAME
            hi = max(lo + 1, (start + max_len) // VAD_FRAME)
            window = smooth[lo:hi]
            if len(window):
                # Из почти одинаково тихих мест берём самое позднее: длиннее контекст.
                quiet = np.flatnonzero(window <= window.min() + 0.02)
                end = (lo + int(quiet[-1])) * VAD_FRAME + VAD_FRAME // 2
            else:
                end = start + max_len
            end = min(max(end, start + min_len), start + max_len, total_samples)
        spans.append((start, end))
        start = end
    kept = []
    for start, end in spans:
        frames = probs[start // VAD_FRAME : -(-end // VAD_FRAME)]
        if len(frames) and float(frames.max()) > SILENT_CHUNK_MAX_PROB:
            kept.append((start, end))
    return [SpeechChunk(i, s, e, sample_rate) for i, (s, e) in enumerate(kept)]


# На длинном куске RNNT порой выбрасывает целые тихие фразы, которые CTC слышит
# («…раньше ездили на автобусе. А теперь? Я чаще хожу пешком.» → «На автобусе хожу
# пешком.»). Такие куски RNNT переделывает короткими окнами, в том числе после
# выравнивания громкости, и берётся вариант, лучше всего совпадающий с CTC.
REDECODE_MIN_S = 4.0
REDECODE_MAX_S = 8.0
REDECODE_MIN_EXTRA_WORDS = 3
LEVEL_MAX_GAIN = 12.0


def level_audio(audio: Any, *, sample_rate: int = 16_000) -> Any:
    """Подтягивает тихую речь к уровню громкой; громкие места и паузы не трогаются.

    Усиление не меньше 1 и не больше LEVEL_MAX_GAIN, считается по огибающей ~0.1 с.
    """
    import numpy as np

    hop = int(0.1 * sample_rate)
    n = len(audio)
    if n < hop:
        return np.asarray(audio, dtype=np.float32)
    padded = np.pad(np.asarray(audio, dtype=np.float32), (0, (-n) % hop))
    env = np.sqrt((padded.reshape(-1, hop).astype(np.float64) ** 2).mean(axis=1))
    env = np.convolve(env, np.ones(4) / 4, mode="same")
    noise = np.percentile(env, 10)
    voiced = env[env > noise * 2]
    target = np.percentile(voiced if len(voiced) else env, 80)
    gain = np.clip(target / np.maximum(env, 1e-6), 1.0, LEVEL_MAX_GAIN)
    # Шум в паузах не раздуваем.
    gain = np.where(env < noise * 1.5, 1.0, gain)
    gain = np.convolve(gain, np.ones(3) / 3, mode="same")
    curve = np.interp(np.arange(n), np.arange(len(gain)) * hop + hop / 2, gain)
    return np.clip(audio * curve, -1.0, 1.0).astype(np.float32)


def _needs_redecode(primary: str, verify: str, threshold: float) -> bool:
    extra = len(_normalise_for_comparison(verify).split()) - len(
        _normalise_for_comparison(primary).split()
    )
    return extra >= REDECODE_MIN_EXTRA_WORDS or text_agreement(primary, verify) < threshold


def _redecode_short(
    model: Any,
    audio: Any,
    probs: Any,
    chunk: SpeechChunk,
    *,
    word_timestamps: bool,
) -> ChunkText:
    """Распознаёт фрагмент окнами REDECODE_*; границы слов — от начала фрагмента."""
    first_frame = chunk.start_sample // VAD_FRAME
    part = audio[chunk.start_sample : chunk.end_sample]
    windows = plan_chunks(
        probs[first_frame : first_frame + -(-len(part) // VAD_FRAME)],
        len(part),
        sample_rate=chunk.sample_rate,
        min_s=REDECODE_MIN_S,
        max_s=REDECODE_MAX_S,
    )
    if not windows:
        return ChunkText("")
    results = _transcribe_batch(
        model,
        [part[w.start_sample : w.end_sample] for w in windows],
        word_timestamps=word_timestamps,
    )
    texts: list[str] = []
    words: list[tuple[str, float, float]] = []
    for window, result in zip(windows, results, strict=True):
        if result.text:
            texts.append(result.text)
        words.extend((t, window.start + a, window.start + b) for t, a, b in result.words)
    if words:
        return ChunkText(" ".join(texts), words[0][1], words[-1][2], tuple(words))
    return ChunkText(" ".join(texts))


def build_speech_chunks(audio: Any, *, sample_rate: int = 16_000) -> list[SpeechChunk]:
    """Делит запись на куски короче лимита GigaAM (25 секунд) по паузам."""
    probs = vad_probabilities(audio, sample_rate=sample_rate)
    return plan_chunks(probs, len(audio), sample_rate=sample_rate)


def load_gigaam(name: str, device: str | None = None) -> Any:
    """GigaAM по имени или пути к дообученному .ckpt; device=None — видеокарта, если есть."""
    import gigaam

    options: dict[str, Any] = {"device": device} if device else {}
    if name.startswith("multilingual_v2"):
        # Язык записи известен: без подсказки модель определяла бы его по каждому куску.
        options["language"] = "ru"
    return gigaam.load_model(name, **options)


class GigaamVoter:
    """GigaAM в роли третьей модели; тот же интерфейс, что у QwenTranscriber."""

    def __init__(self, name: str) -> None:
        self.model = load_gigaam(name)
        self.model_id = name

    def transcribe(self, batch: Sequence[Any]) -> list[str]:
        return [result.text for result in _transcribe_batch(self.model, list(batch))]

    def close(self) -> None:
        self.model = None
        _release_cuda_memory()


def load_voter(name: str) -> Any:
    """Ещё один голос: GigaAM из списка или Qwen3-ASR."""
    info = find_model(name)
    if info is not None and info.source == "gigaam":
        return GigaamVoter(name)
    from a2t_lib.qwen_asr import QwenTranscriber

    return QwenTranscriber(name)


def _decode_text(
    model: Any, encoded: Any, encoded_len: Any, length: Any, word_timestamps: bool
) -> Any:
    """Текст и слова пакета; у моделей с двумя выходами считается только нужный."""
    heads = getattr(model, "heads", None)
    if heads is not None and TEXT_HEAD in heads:
        return model._decode_head(
            heads[TEXT_HEAD],
            model.decodings[TEXT_HEAD],
            encoded,
            encoded_len,
            length,
            word_timestamps,
        )
    decoded = model._decode(encoded, encoded_len, length, word_timestamps)
    return decoded[TEXT_HEAD] if isinstance(decoded, dict) else decoded


def _transcribe_batch(
    model: Any, batch: list[Any], *, word_timestamps: bool = False
) -> list[ChunkText]:
    """Один проход GigaAM по нескольким фрагментам, дополненным нулями до общей длины."""
    try:
        import numpy as np
        import torch
    except ImportError as exc:  # pragma: no cover - понятная ошибка для optional dependency
        raise RuntimeError(
            "Высокоточный режим не установлен. Запустите setup_accuracy.bat."
        ) from exc

    lengths = [max(len(samples), MIN_SAMPLES) for samples in batch]
    wav = torch.zeros(len(batch), max(lengths), dtype=torch.float32)
    for i, samples in enumerate(batch):
        part = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))
        wav[i, : len(part)] = part
    # Звук всегда float32: веса энкодера на GPU в fp16, но спектр считается точнее.
    wav = wav.to(model._device)
    length = torch.tensor(lengths, dtype=torch.long, device=model._device)
    with torch.inference_mode():
        encoded, encoded_len = model.forward(wav, length)
        decoded = _decode_text(model, encoded, encoded_len, length, word_timestamps)
    out: list[ChunkText] = []
    for text, words in decoded:
        timed = [w for w in words or [] if w.end > w.start]
        if timed:
            out.append(
                ChunkText(
                    str(text).strip(),
                    float(timed[0].start),
                    float(timed[-1].end),
                    tuple((str(w.text), float(w.start), float(w.end)) for w in timed),
                )
            )
        else:
            out.append(ChunkText(str(text).strip()))
    return out


def _retry_empty(
    model: Any,
    audio: Any,
    chunks: list[SpeechChunk],
    chunk: SpeechChunk,
    *,
    word_timestamps: bool,
) -> ChunkText:
    """Повторно распознаёт фрагмент отдельно, расширив его, но не заходя на соседей."""
    pad = round(EMPTY_RETRY_PAD * chunk.sample_rate)
    lower = chunks[chunk.index - 1].end_sample if chunk.index > 0 else 0
    upper = chunks[chunk.index + 1].start_sample if chunk.index + 1 < len(chunks) else len(audio)
    start = max(lower, chunk.start_sample - pad)
    end = min(upper, chunk.end_sample + pad)
    result = _transcribe_batch(model, [audio[start:end]], word_timestamps=word_timestamps)[0]
    # Границы слов считаются от начала расширенного окна — переводим к началу фрагмента.
    shift = (start - chunk.start_sample) / chunk.sample_rate
    if result.speech_start is None or result.speech_end is None:
        return ChunkText(result.text)
    return ChunkText(
        result.text,
        result.speech_start + shift,
        result.speech_end + shift,
        tuple((text, a + shift, b + shift) for text, a, b in result.words),
    )


def _best_against_verify(
    first: ChunkText,
    second: ChunkText,
    chunk: SpeechChunk,
    refine: Callable[[SpeechChunk, bool], list[ChunkText]],
    threshold: float,
    word_timestamps: bool,
) -> ChunkText:
    """Если RNNT заметно расходится с CTC, пробует короткие окна и берёт лучший вариант."""
    if not _needs_redecode(first.text, second.text, threshold):
        return first
    best, best_score = first, text_agreement(first.text, second.text)
    for candidate in refine(chunk, word_timestamps):
        score = text_agreement(candidate.text, second.text)
        if score > best_score + 0.01:
            best, best_score = candidate, score
    return best


def _is_out_of_memory(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _release_cuda_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def default_batch_size(model: Any) -> int:
    return CUDA_BATCH_SIZE if str(getattr(model, "_device", "cpu")).startswith("cuda") else 1


def _device_label(model: Any) -> str:
    device = str(getattr(model, "_device", "cpu"))
    if not device.startswith("cuda"):
        return "CPU — для ускорения установите CUDA-сборку PyTorch (setup_accuracy.bat)"
    try:
        import torch

        return f"{device} · {torch.cuda.get_device_name(torch.device(device))}"
    except Exception:
        return device


def load_corrections(path: Path | None, audio_name: str) -> list[ManualCorrection]:
    if path is None:
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get(audio_name, []) if isinstance(data, dict) else []
    corrections: list[ManualCorrection] = []
    for row in rows:
        corrections.append(
            ManualCorrection(
                start=float(row["start"]),
                end=float(row["end"]),
                find=str(row["find"]),
                replace=str(row["replace"]),
                note=str(row.get("note", "")),
            )
        )
    return corrections


def apply_manual_corrections(
    segments: list[Segment], corrections: list[ManualCorrection]
) -> tuple[list[Segment], list[str]]:
    log: list[str] = []
    output: list[Segment] = []
    used: set[int] = set()
    for segment in segments:
        text = segment.text
        for i, correction in enumerate(corrections):
            if segment.end <= correction.start or segment.start >= correction.end:
                continue
            if correction.find not in text:
                continue
            text = text.replace(correction.find, correction.replace, 1)
            used.add(i)
            note = f" — {correction.note}" if correction.note else ""
            log.append(
                f"[{format_ts(segment.start)} -> {format_ts(segment.end)}] "
                f"{correction.find!r} → {correction.replace!r}{note}"
            )
        output.append(Segment(segment.start, segment.end, text))
    for i, correction in enumerate(corrections):
        if i not in used:
            log.append(
                f"НЕ ПРИМЕНЕНО [{format_ts(correction.start)} -> "
                f"{format_ts(correction.end)}]: {correction.find!r}"
            )
    return output, log


def _checkpoint_metadata(
    audio_path: Path,
    primary_model: str,
    verify_model: str,
    chunks: list[SpeechChunk],
    voters: Sequence[str] = (),
) -> dict[str, Any]:
    stat = audio_path.stat()
    metadata: dict[str, Any] = {
        "schema": 2,
        "audio": str(audio_path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "primary_model": primary_model,
        "verify_model": verify_model,
        "chunks": len(chunks),
    }
    if voters:
        metadata["voters"] = list(voters)
    return metadata


def _span(row: AccuracyRow) -> str:
    return f"[{format_ts(row.chunk.start)} -> {format_ts(row.chunk.end)}]"


def _apply_vote(row: AccuracyRow, journal: list[str]) -> AccuracyRow:
    """Голосование моделей поверх RNNT; таймкоды слов переносятся на новый текст."""
    result = vote_text(row.primary_text, row.verify_text, *row.voter_texts)
    if not result.changes:
        return row
    for old, new in result.changes:
        journal.append(f"{_span(row)} «{old or '—пропуск—'}» → «{new or '—удалено—'}»")
    return replace(
        row,
        primary_text=result.text,
        original_text=row.primary_text,
        words=retarget_words(row.words, result.text),
    )


def _arbitrate(
    rows: list[AccuracyRow],
    disputed: Sequence[int],
    model_name: str,
    names: Sequence[str],
    *,
    log: Callable[[str], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> list[AccuracyRow]:
    """Спорные фрагменты отдаёт локальной LLM: она выбирает один из готовых вариантов."""
    from a2t_lib.arbiter import CONTEXT_CHUNKS, Arbiter

    if log:
        log(f"LLM-сверка {len(disputed)} спорных мест: загрузка {model_name}…")
    arbiter = Arbiter(model_name)
    out = list(rows)
    try:
        for n, i in enumerate(disputed, 1):
            if cancel_check and cancel_check():
                raise InterruptedError("Высокоточная транскрибация отменена")
            row = rows[i]
            options: list[tuple[str, str]] = []
            seen: set[str] = set()
            for name, text in zip(
                names, (row.primary_text, row.verify_text, *row.voter_texts), strict=True
            ):
                key = _normalise_for_comparison(text)
                if key and key not in seen:
                    seen.add(key)
                    options.append((name, text))
            if len(options) < 2:
                continue
            before = [r.primary_text for r in out[max(0, i - CONTEXT_CHUNKS) : i]]
            after = [r.primary_text for r in rows[i + 1 : i + 1 + CONTEXT_CHUNKS]]
            choice = arbiter.choose([text for _, text in options], before, after)
            if choice is None:
                out[i] = replace(row, arbiter_choice="?")
            elif choice == 0:
                out[i] = replace(row, arbiter_choice=options[0][0])
            else:
                name, text = options[choice]
                out[i] = replace(
                    row,
                    primary_text=text,
                    original_text=row.original_text or row.primary_text,
                    words=retarget_words(row.words, text),
                    arbiter_choice=name,
                )
            if log and (n % 20 == 0 or n == len(disputed)):
                log(f"LLM-сверка: {n}/{len(disputed)}")
    finally:
        arbiter.close()
    return out


def _load_checkpoint(path: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return []
    try:
        header = json.loads(lines[0])
        rows = [json.loads(line) for line in lines[1:] if line.strip()]
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    if header != metadata:
        return []
    expected = list(range(len(rows)))
    if [int(row.get("index", -1)) for row in rows] != expected:
        return []
    return rows


def _open_checkpoint(path: Path, metadata: dict[str, Any], rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        return path.open("a", encoding="utf-8", newline="\n")
    handle = path.open("w", encoding="utf-8", newline="\n")
    handle.write(json.dumps(metadata, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
    return handle


def high_accuracy_paths(audio_path: Path, output_dir: Path | None = None) -> dict[str, Path]:
    out = (output_dir or audio_path.parent).resolve()
    stem = audio_path.stem
    return {
        "txt": out / f"{stem}_high_accuracy.txt",
        "plain": out / f"{stem}_high_accuracy_plain.txt",
        "srt": out / f"{stem}_high_accuracy.srt",
        "review": out / f"{stem}_high_accuracy_review.txt",
        "log": out / f"{stem}_high_accuracy_corrections.txt",
        "data": data_path(out / f"{stem}_high_accuracy.txt"),
        "checkpoint": out / f"{stem}_high_accuracy.partial.jsonl",
    }


def _row_segment(row: AccuracyRow) -> tuple[Segment, bool]:
    """Сегмент итога и признак «текст взят у проверочной модели».

    Основной декодер промолчал, а проверочный услышал речь: лучше текст CTC с пометкой
    в review, чем потерянная реплика.
    """
    from_verify = not row.primary_text.strip() and bool(_normalise_for_comparison(row.verify_text))
    return Segment(*row.bounds, row.verify_text if from_verify else row.primary_text), from_verify


@dataclass(frozen=True)
class _Written:
    """Что получилось после словаря и ручных исправлений — для журнала прогона."""

    segments: list[Segment]
    dictionary_log: list[str]
    correction_log: list[str]


def _write_transcript(
    paths: dict[str, Path],
    audio_name: str,
    segments: list[Segment],
    segment_words: Sequence[tuple[TimedWord, ...]],
    turns: Sequence[SpeakerTurn] | None,
    diarization: DiarizationOptions | None,
    dictionary: list[Replacement],
    corrections: list[ManualCorrection],
    used_models: Sequence[str],
    log: Callable[[str], None] | None,
) -> _Written:
    """Делит текст по голосам, применяет словарь и исправления, пишет TXT, plain и SRT."""
    # Говорящие делят сегменты по словам, поэтому идут раньше словаря и ручных правок:
    # правки ложатся уже на готовые реплики.
    raw_labels: list[str | None] | None = None
    if turns:
        segments, raw_labels = split_by_speaker(segments, segment_words, turns)
    # Сначала словарь: ручные исправления пишутся по тексту, который уже прошёл словарь.
    segments, dictionary_log = apply_dictionary(segments, dictionary)
    if dictionary_log and log:
        log(dictionary_log[-1])
    segments, correction_log = apply_manual_corrections(segments, corrections)
    header = f"# Высокоточный транскрипт | {audio_name} | {' + '.join(used_models)}"
    speakers = None
    if turns and diarization is not None and segments:
        speakers = render_with_speakers(
            segments, turns, diarization.speaker_names, header, raw_labels
        )
    if speakers:
        _write_text(paths["txt"], speakers.txt)
        _write_text(paths["plain"], speakers.plain)
        _write_text(paths["srt"], speakers.srt)
    else:
        _write_text(paths["txt"], segments_to_txt(segments, header))
        _write_text(paths["plain"], segments_to_plain(segments) + "\n")
        _write_text(paths["srt"], segments_to_srt(segments))
    return _Written(segments, dictionary_log, correction_log)


def redo_speakers(
    audio_path: Path,
    txt_path: Path,
    diarization: DiarizationOptions,
    *,
    dictionary_path: Path | None = None,
    corrections_path: Path | None = None,
    log: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Path]:
    """Заново делит готовую расшифровку по голосам, не распознавая речь ещё раз.

    Нужен *.data.json от прогона. Текст собирается из него заново, поэтому правки,
    сделанные в TXT руками, пропадут: копию делает вызывающий код.
    """
    from faster_whisper.audio import decode_audio

    audio_path, txt_path = Path(audio_path), Path(txt_path)
    data = load_data(data_path(txt_path))
    if data is None or not data.chunks:
        raise RuntimeError(
            f"Рядом с {txt_path.name} нет данных распознавания (*.data.json): "
            "расшифруйте запись заново с нужным числом говорящих."
        )
    dictionary = load_dictionary(dictionary_path)
    corrections = load_corrections(corrections_path, audio_path.name)
    segments: list[Segment] = []
    words: list[tuple[TimedWord, ...]] = []
    for index, chunk in enumerate(data.chunks):
        timed = tuple(TimedWord(str(t), float(a), float(b)) for t, a, b in chunk["words"])
        row = AccuracyRow(
            SpeechChunk(index, round(chunk["start"] * 16_000), round(chunk["end"] * 16_000)),
            str(chunk["final"]),
            str(chunk["verify"]),
            timed[0].start if timed else None,
            timed[-1].end if timed else None,
            timed,
        )
        segment, _ = _row_segment(row)
        if not is_junk(segment)[0]:
            segments.append(segment)
            words.append(timed)
    if log:
        log(f"Декодирование {audio_path.name}…")
    audio = decode_audio(str(audio_path), sampling_rate=16_000)
    turns = diarize_audio(audio_path, diarization, log=log, cancel_check=cancel_check, audio=audio)
    if not turns:
        raise RuntimeError("Голоса в записи не найдены, расшифровка осталась прежней.")
    folder, name = txt_path.parent, txt_path.name
    stem = name.removesuffix("_high_accuracy.txt").removesuffix(".txt")
    paths = high_accuracy_paths(folder / f"{stem}{audio_path.suffix}", folder)
    paths["txt"] = txt_path
    used = [data.models[role] for role in TEXT_ROLES if role in data.models]
    _write_transcript(
        paths,
        audio_path.name,
        segments,
        words,
        turns,
        diarization,
        dictionary,
        corrections,
        used,
        log,
    )
    data.turns = turns
    data.diarizer = resolve_engine(diarization.engine)
    save_data(data_path(txt_path), data)
    return paths


def transcribe_high_accuracy(
    audio_path: Path,
    *,
    output_dir: Path | None = None,
    corrections_path: Path | None = None,
    primary_model_name: str = DEFAULT_PRIMARY_MODEL,
    verify_model_name: str = DEFAULT_VERIFY_MODEL,
    agreement_threshold: float = 0.86,
    progress: Callable[[int, int, float], None] | None = None,
    log: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    diarization: DiarizationOptions | None = None,
    dictionary_path: Path | None = None,
    batch_size: int | None = None,
    voter_names: Sequence[str] = (),
    arbiter_model_name: str | None = None,
) -> dict[str, Path]:
    """Создаёт локальный RU-транскрипт и проверяет каждый фрагмент вторым декодером.

    batch_size — фрагментов за один проход (None: 8 на CUDA, 1 на CPU).
    dictionary_path — глобальный словарь замен (см. a2t_lib.dictionary).
    voter_names — ещё одна или две модели для голосования (см. VOTER_MODELS и vote_text).
    arbiter_model_name — локальная LLM, выбирающая вариант в оставшихся спорных местах.
    primary_model_name может быть путём к дообученному .ckpt (finetune_gigaam.py).

    Рядом с текстом остаётся *_high_accuracy.data.json: что услышала каждая модель, время
    слов и реплики по голосам. По нему потом проверяют и правят текст (api.py).
    """
    if len(voter_names) > len(VOTER_ROLES):
        raise ValueError(f"Дополнительных голосов может быть не больше {len(VOTER_ROLES)}")
    audio_path = Path(audio_path).expanduser().resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    try:
        import gigaam  # noqa: F401
        from faster_whisper.audio import decode_audio
    except ImportError as exc:
        raise RuntimeError(
            "Высокоточный режим не установлен. Запустите setup_accuracy.bat."
        ) from exc

    paths = high_accuracy_paths(audio_path, output_dir)
    paths["txt"].parent.mkdir(parents=True, exist_ok=True)
    # Ошибку в словаре лучше показать до часового прогона, а не после.
    dictionary = load_dictionary(dictionary_path)
    names = [primary_model_name, verify_model_name, *voter_names]
    for name in (*names, arbiter_model_name):
        if name:
            ensure_model(name, log=log, cancel_check=cancel_check)
    if log:
        log(f"Декодирование {audio_path.name} и поиск речевых фрагментов…")
    audio = decode_audio(str(audio_path), sampling_rate=16_000)
    chunks = build_speech_chunks(audio)
    if not chunks:
        raise RuntimeError(f"В файле {audio_path.name} речь не найдена")

    metadata = _checkpoint_metadata(
        audio_path, primary_model_name, verify_model_name, chunks, voter_names
    )
    saved_rows = _load_checkpoint(paths["checkpoint"], metadata)
    if saved_rows and log:
        log(f"Найдена контрольная точка: {len(saved_rows)}/{len(chunks)} фрагментов")
    if cancel_check and cancel_check():
        raise InterruptedError("Высокоточная транскрибация отменена")
    if log:
        log(f"Загрузка {primary_model_name}…")
    primary_model = load_gigaam(primary_model_name)
    if log:
        log(f"Устройство GigaAM: {_device_label(primary_model)}")
    if cancel_check and cancel_check():
        raise InterruptedError("Высокоточная транскрибация отменена")
    if log:
        log(f"Загрузка проверочной {verify_model_name}…")
    verify_model = load_gigaam(verify_model_name)
    voters: list[Any] = []
    if len(saved_rows) < len(chunks):
        for name in voter_names:
            if log:
                log(f"Загрузка модели {name}…")
            voters.append(load_voter(name))
    size = default_batch_size(primary_model) if batch_size is None else max(1, batch_size)
    if log:
        log(f"Слушают {len(names)} модели: {len(chunks)} речевых фрагментов, по {size} за проход")
    word_timestamps = True
    pending = chunks[len(saved_rows) :]
    # VAD и выровненная громкость нужны только для переделки, считаются по требованию.
    lazy: dict[str, Any] = {}

    def refine(chunk: SpeechChunk, stamps: bool) -> list[ChunkText]:
        if "probs" not in lazy:
            lazy["probs"] = vad_probabilities(audio)
            lazy["levelled"] = level_audio(audio)
        return [
            _redecode_short(primary_model, source, lazy["probs"], chunk, word_timestamps=stamps)
            for source in (audio, lazy["levelled"])
        ]

    with _open_checkpoint(paths["checkpoint"], metadata, saved_rows) as checkpoint:
        while pending:
            if cancel_check and cancel_check():
                raise InterruptedError("Высокоточная транскрибация отменена")
            group = pending[:size]
            samples = [audio[chunk.start_sample : chunk.end_sample] for chunk in group]
            try:
                try:
                    primary = _transcribe_batch(
                        primary_model, samples, word_timestamps=word_timestamps
                    )
                except Exception as exc:
                    if not word_timestamps or _is_out_of_memory(exc):
                        raise
                    # Границы слов — улучшение, а не условие: без них работаем по VAD.
                    word_timestamps = False
                    if log:
                        log(f"Границы слов недоступны ({exc}); используются границы VAD")
                    primary = _transcribe_batch(primary_model, samples)
                primary = [
                    first
                    if first.text
                    else _retry_empty(
                        primary_model, audio, chunks, chunk, word_timestamps=word_timestamps
                    )
                    for chunk, first in zip(group, primary, strict=True)
                ]
                if cancel_check and cancel_check():
                    raise InterruptedError("Высокоточная транскрибация отменена")
                verify = _transcribe_batch(verify_model, samples)
                heard = [voter.transcribe(samples) for voter in voters]
                primary = [
                    _best_against_verify(
                        first, second, chunk, refine, agreement_threshold, word_timestamps
                    )
                    for chunk, first, second in zip(group, primary, verify, strict=True)
                ]
            except Exception as exc:
                if size == 1 or not _is_out_of_memory(exc):
                    raise
                _release_cuda_memory()
                size = max(1, size // 2)
                if log:
                    log(f"Не хватило видеопамяти — уменьшаю пакет до {size}")
                continue
            # Строки пишутся в порядке индексов, поэтому продолжение работает как раньше.
            for number, (chunk, first, second) in enumerate(
                zip(group, primary, verify, strict=True)
            ):
                row: dict[str, Any] = {
                    "index": chunk.index,
                    "start": chunk.start,
                    "end": chunk.end,
                    "primary": first.text,
                    "verify": second.text,
                    "voters": [texts[number] for texts in heard],
                }
                if first.speech_start is not None and first.speech_end is not None:
                    row["speech_start"] = round(chunk.start + first.speech_start, 3)
                    row["speech_end"] = round(chunk.start + first.speech_end, 3)
                if first.words:
                    row["words"] = [
                        [text, round(chunk.start + start, 3), round(chunk.start + end, 3)]
                        for text, start, end in first.words
                    ]
                checkpoint.write(json.dumps(row, ensure_ascii=False) + "\n")
                saved_rows.append(row)
            checkpoint.flush()
            os.fsync(checkpoint.fileno())
            pending = pending[len(group) :]
            if progress:
                progress(len(saved_rows), len(chunks), group[-1].end)

    rows = [
        AccuracyRow(
            SpeechChunk(
                int(row["index"]),
                round(float(row["start"]) * 16_000),
                round(float(row["end"]) * 16_000),
            ),
            str(row["primary"]),
            str(row["verify"]),
            row.get("speech_start"),
            row.get("speech_end"),
            tuple(TimedWord(str(t), float(a), float(b)) for t, a, b in row.get("words", [])),
            voter_texts=tuple(str(text) for text in row.get("voters", [])),
        )
        for row in saved_rows
    ]
    for voter in voters:
        voter.close()
    voters.clear()
    vote_log: list[str] = []
    rows = [_apply_vote(row, vote_log) for row in rows]
    # Спорными остаются места, где итог не подтверждает ни одна другая модель.
    flagged = [
        bool(row.primary_text.strip()) and not row.confirmed(agreement_threshold) for row in rows
    ]
    if arbiter_model_name and any(flagged):
        _release_cuda_memory()
        rows = _arbitrate(
            rows,
            [i for i, flag in enumerate(flagged) if flag],
            arbiter_model_name,
            names,
            log=log,
            cancel_check=cancel_check,
        )
    segments: list[Segment] = []
    segment_words: list[tuple[TimedWord, ...]] = []
    discarded: list[str] = []
    arbiter_log: list[str] = []
    models_line = f"# Основной: {primary_model_name}; проверочный: {verify_model_name}"
    if voter_names:
        models_line += f"; голосуют также: {', '.join(voter_names)}"
    if arbiter_model_name:
        models_line += f"; LLM-сверка: {arbiter_model_name}"
    review: list[str] = [
        f"# Контроль точности — {audio_path.name}",
        models_line,
        "# Низкое согласие моделей не означает ошибку, но требует прослушивания.",
        "# Выбор LLM — догадка по смыслу, а не прослушивание: проверьте такие места.\n",
    ]
    for row, flag in zip(rows, flagged, strict=True):
        segment, from_verify = _row_segment(row)
        junk, reason = is_junk(segment)
        if junk:
            discarded.append(
                f"[{format_ts(segment.start)} -> {format_ts(segment.end)}] "
                f"Удалено ({reason}): {segment.text}"
            )
            continue
        segments.append(segment)
        segment_words.append(row.words)
        others = list(zip(voter_names, row.voter_texts, strict=True))
        voter_lines = [f"{name}: {text}" for name, text in others]
        if from_verify:
            # Ещё одна модель услышала то же самое — реплика подтверждена.
            if any(
                text and text_agreement(row.verify_text, text) >= agreement_threshold
                for _, text in others
            ):
                continue
            review.extend(
                [
                    f"{_span(row)} текст только от {verify_model_name}",
                    f"{verify_model_name}: {row.verify_text}",
                    *voter_lines,
                    "",
                ]
            )
        elif flag:
            title = f"{_span(row)} согласие={row.agreement:.0%}"
            if row.arbiter_choice == "?":
                title += " · LLM не дала ответа"
            elif row.arbiter_choice:
                title += f" · LLM выбрала вариант {row.arbiter_choice}"
            review.extend(
                [
                    title,
                    f"{primary_model_name}: {row.original_text or row.primary_text}",
                    f"{verify_model_name}: {row.verify_text}",
                    *voter_lines,
                    *([f"ИТОГ: {row.primary_text}"] if row.original_text else []),
                    "",
                ]
            )
            if row.arbiter_choice and row.arbiter_choice not in ("?", primary_model_name):
                arbiter_log.append(f"{_span(row)} {row.arbiter_choice}: «{row.primary_text}»")

    turns = diarization_turns(
        audio_path, diarization, log=log, cancel_check=cancel_check, audio=audio
    )
    written = _write_transcript(
        paths,
        audio_path.name,
        segments,
        segment_words,
        turns,
        diarization,
        dictionary,
        load_corrections(corrections_path, audio_path.name),
        names,
        log,
    )
    _write_text(paths["review"], "\n".join(review).rstrip() + "\n")
    log_lines = [
        f"# Ручные исправления — {audio_path.name}",
        *written.correction_log,
        "",
        "# Глобальный словарь",
        *(written.dictionary_log or ["Словарь не задан."]),
        "",
    ]
    if voter_names:
        log_lines += [
            "# Исправлено голосованием (большинство моделей против основной)",
            *(vote_log or ["Ничего."]),
            "",
        ]
    if arbiter_model_name:
        log_lines += ["# Выбор LLM в спорных местах", *(arbiter_log or ["Ничего."]), ""]
    log_lines += [
        "# Автоматически отброшено",
        *(discarded or ["Ничего."]),
    ]
    _write_text(paths["log"], "\n".join(log_lines).rstrip() + "\n")
    save_data(
        paths["data"],
        build_data(
            audio_path,
            models={
                "primary": primary_model_name,
                "verify": verify_model_name,
                **dict(zip(VOTER_ROLES, voter_names, strict=False)),
                "arbiter": arbiter_model_name or "",
            },
            chunks=[
                {
                    "start": round(row.chunk.start, 3),
                    "end": round(row.chunk.end, 3),
                    "primary": row.original_text or row.primary_text,
                    "verify": row.verify_text,
                    **dict(zip(VOTER_ROLES, row.voter_texts, strict=False)),
                    "final": row.primary_text,
                    "flagged": flag,
                    "words": [[w.text, round(w.start, 3), round(w.end, 3)] for w in row.words],
                }
                for row, flag in zip(rows, flagged, strict=True)
            ],
            turns=turns or [],
            diarizer=resolve_engine(diarization.engine) if turns and diarization else "",
        ),
    )
    paths["checkpoint"].unlink(missing_ok=True)
    if log:
        voted = f"; исправлено голосованием {len(vote_log)}" if voter_names else ""
        count = len(written.segments)
        log(f"Готово: {count} сегментов; для проверки отмечено {sum(flagged)}{voted}")
    return paths
