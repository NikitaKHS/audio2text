"""Локальное разделение речи по говорящим и разметка сегментов.

Моделей две: pyannote community-1 (скачивается один раз в папку models/, нужен токен) и
NVIDIA Nemotron 3 (a2t_lib.nemotron, без токена). После загрузки обе работают без сети.
Чистые функции (assign_speakers, merge_speaker_segments, форматирование) не требуют модели.
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from a2t_lib.postprocess import Segment
from a2t_lib.timestamps import ts_srt

DIARIZATION_REPO = "pyannote/speaker-diarization-community-1"
DIARIZATION_MODEL_DIR = (
    Path(__file__).resolve().parent.parent / "models" / "pyannote-speaker-diarization-community-1"
)
SAMPLE_RATE = 16_000
PYANNOTE = "pyannote"
NEMOTRON = "nemotron"
ENGINES: dict[str, str] = {
    NEMOTRON: "Nemotron 3 от NVIDIA",
    PYANNOTE: "pyannote community-1",
}
UNKNOWN_SPEAKER = "Не определён"
# Сегмент без пересечения с репликами относим к ближайшей, если она не дальше этого.
NEAREST_TURN_MAX_GAP = 2.0
# Авто для pyannote: обычно в беседе двое, иногда трое. С фиксированными двумя голосами
# модель сливала двух похожих по голосу людей в одного говорящего.
AUTO_MIN_SPEAKERS = 2
AUTO_MAX_SPEAKERS = 3
# Лишний «третий» голос в беседе двоих — это короткие обрывки реплик одного из них:
# мало речи и почти тот же голосовой отпечаток. Настоящий третий участник на записях
# отличался заметно (сходство ≤ 0,3), осколки — нет (≈ 0,7).
STRAY_SPEAKER_MAX_SHARE = 0.10
STRAY_SPEAKER_MIN_SIMILARITY = 0.6

# step, completed (0..1) — для строки статуса в GUI
DiarizeProgressFn = Callable[[str, float], None]

_STEP_LABELS = {
    "segmentation": "поиск реплик",
    "speaker_counting": "подсчёт говорящих",
    "embeddings": "голосовые отпечатки",
    "discrete_diarization": "сборка реплик",
}


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass
class DiarizationOptions:
    """Что передаёт GUI/CLI в движки. num_speakers=None — определить автоматически (2–3)."""

    enabled: bool = False
    num_speakers: int | None = None
    speaker_names: Sequence[str] = ()
    # pyannote, nemotron или auto: что установлено (см. resolve_engine).
    engine: str = "auto"
    device: str = "auto"
    model_dir: Path = field(default_factory=lambda: default_model_dir())
    progress: DiarizeProgressFn | None = None


@dataclass(frozen=True)
class SpeakerParagraph:
    start: float
    end: float
    speaker: str
    text: str


# ── Установка ────────────────────────────────────────────────────────────────


def default_model_dir() -> Path:
    override = os.environ.get("A2T_DIARIZATION_MODEL")
    return Path(override).expanduser() if override else DIARIZATION_MODEL_DIR


def diarization_package_installed() -> bool:
    from importlib.util import find_spec

    return find_spec("pyannote") is not None and find_spec("pyannote.audio") is not None


def diarization_model_downloaded(path: Path | None = None) -> bool:
    return ((path or default_model_dir()) / "config.yaml").is_file()


def engine_problem(engine: str) -> str:
    """Чего не хватает модели разделения голосов; пустая строка — можно запускать.

    Веса Nemotron скачиваются сами при первом запуске, поэтому их отсутствие не ошибка.
    """
    if engine == NEMOTRON:
        from a2t_lib.models import find_model, package_problem

        info = find_model(NEMOTRON)
        return package_problem(info) if info else "Неизвестная модель"
    if engine != PYANNOTE:
        return f"Неизвестная модель разделения голосов: {engine}"
    if diarization_package_installed() and diarization_model_downloaded():
        return ""
    return "Нужна установка: setup_diarization.bat (бесплатный токен Hugging Face)."


def resolve_engine(engine: str = "auto") -> str:
    """auto — Nemotron; pyannote, если для Nemotron чего-то не хватает.

    На семи вычитанных беседах Nemotron отнёс к верному человеку 97 % слов, pyannote — 95 %,
    а без подсказки о числе людей — 93 %.
    """
    if engine != "auto":
        return engine
    if engine_problem(NEMOTRON) and not engine_problem(PYANNOTE):
        return PYANNOTE
    return NEMOTRON


def diarization_installed() -> bool:
    """Есть ли чем разделять голоса. Быстрая проверка без импорта PyTorch."""
    return not engine_problem(resolve_engine())


def download_model(token: str | None, target: Path | None = None) -> Path:
    """Однократно скачивает gated-модель. Токен используется только здесь и нигде не хранится."""
    from huggingface_hub import snapshot_download

    target = target or default_model_dir()
    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=DIARIZATION_REPO, local_dir=str(target), token=token or None)
    if not diarization_model_downloaded(target):
        raise RuntimeError(f"В {target} нет config.yaml — загрузка неполная")
    return target


# ── Чистые функции разметки ──────────────────────────────────────────────────


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers(
    segments: Sequence[Segment],
    turns: Sequence[SpeakerTurn],
    *,
    max_gap: float = NEAREST_TURN_MAX_GAP,
) -> list[str | None]:
    """Для каждого сегмента — говорящий с наибольшим суммарным пересечением по времени.

    Без пересечения берётся ближайшая реплика не дальше max_gap, иначе None.
    """
    ordered = sorted(turns, key=lambda t: t.start)
    result: list[str | None] = []
    for seg in segments:
        totals: dict[str, float] = {}
        for turn in ordered:
            if turn.start >= seg.end:
                break
            ov = _overlap(seg.start, seg.end, turn.start, turn.end)
            if ov > 0:
                totals[turn.speaker] = totals.get(turn.speaker, 0.0) + ov
        if totals:
            # при равенстве — тот, кто встретился раньше (dict сохраняет порядок)
            result.append(max(totals, key=lambda k: totals[k]))
            continue
        nearest: tuple[float, str] | None = None
        for turn in ordered:
            gap = max(turn.start - seg.end, seg.start - turn.end, 0.0)
            if gap <= max_gap and (nearest is None or gap < nearest[0]):
                nearest = (gap, turn.speaker)
        result.append(nearest[1] if nearest else None)
    return result


def clean_names(names: Sequence[str]) -> list[str]:
    """Имена без лишних пробелов. Пустое в середине остаётся: это «третьего зовут так»."""
    cleaned = [name.strip() for name in names]
    while cleaned and not cleaned[-1]:
        cleaned.pop()
    return cleaned


def speaker_display_names(
    labels: Sequence[str | None], custom_names: Sequence[str] = ()
) -> dict[str, str]:
    """Сырые метки (SPEAKER_00…) → «Спикер N» в порядке первого появления в тексте.

    custom_names[i] заменяет имя i-го по порядку говорящего, пустые строки игнорируются.
    """
    mapping: dict[str, str] = {}
    for label in labels:
        if label is None or label in mapping:
            continue
        index = len(mapping)
        custom = custom_names[index].strip() if index < len(custom_names) else ""
        mapping[label] = custom or f"Спикер {index + 1}"
    return mapping


def label_segments(
    segments: Sequence[Segment],
    turns: Sequence[SpeakerTurn],
    custom_names: Sequence[str] = (),
    raw_labels: Sequence[str | None] | None = None,
) -> list[str]:
    """Имя говорящего для каждого сегмента; raw_labels — уже найденные сырые метки."""
    raw = list(raw_labels) if raw_labels is not None else assign_speakers(segments, turns)
    names = speaker_display_names(raw, custom_names)
    return [names[label] if label is not None else UNKNOWN_SPEAKER for label in raw]


@dataclass(frozen=True)
class TimedWord:
    """Слово распознавателя с абсолютными границами в секундах."""

    text: str
    start: float
    end: float


# Таймкоды слов GigaAM RNNT чуть раньше границ pyannote: со сдвигом последнее слово
# реплики реже уходит следующему говорящему (подобрано на живых записях).
WORD_SPEAKER_SHIFT = 0.1
# Другой голос внутри фразы признаётся сменой говорящего, только если он звучит
# заметно; короче — это ошибка диаризации на стыке голосов.
PHRASE_SWITCH_MIN_WORDS = 3
PHRASE_SWITCH_MIN_SECONDS = 0.8
# …или если он отделён от остальной фразы паузами: ответ «Двенадцать» без точки.
PHRASE_SWITCH_PAUSE = 0.35
_SENTENCE_END = (".", "?", "!", "…")
_DASHES = {"—", "–", "-"}


def _phrases(words: Sequence[TimedWord]) -> list[list[int]]:
    """Индексы слов по фразам: тире открывает реплику, знак конца предложения закрывает."""
    phrases: list[list[int]] = []
    current: list[int] = []
    for i, word in enumerate(words):
        if word.text in _DASHES and current:
            phrases.append(current)
            current = []
        current.append(i)
        if word.text.endswith(_SENTENCE_END):
            phrases.append(current)
            current = []
    if current:
        phrases.append(current)
    return phrases


def _is_strong_run(words: Sequence[TimedWord], runs: Sequence[Sequence[int]], k: int) -> bool:
    """Заметен ли кусок другого голоса внутри фразы: по длине или по паузам вокруг."""
    run = runs[k]
    spoken = [i for i in run if words[i].text not in _DASHES]
    seconds = words[run[-1]].end - words[run[0]].start
    if len(spoken) >= PHRASE_SWITCH_MIN_WORDS and seconds >= PHRASE_SWITCH_MIN_SECONDS:
        return True
    # Края фразы уже отделены от соседних фраз: пауза нужна только внутри.
    before = words[run[0]].start - words[runs[k - 1][-1]].end if k else math.inf
    last = k == len(runs) - 1
    after = math.inf if last else words[runs[k + 1][0]].start - words[run[-1]].end
    return min(before, after) >= PHRASE_SWITCH_PAUSE


def _phrase_labels(words: Sequence[TimedWord], labels: list[str | None]) -> list[str | None]:
    """Сглаживает пословные метки внутри фраз распознавателя.

    Фраза получает говорящего, который звучит в ней дольше; заметный кусок другого
    голоса (PHRASE_SWITCH_*) остаётся отдельной репликой — так бывает, когда собеседник
    отвечает, не дождавшись точки.
    """
    out = list(labels)
    for phrase in _phrases(words):
        runs: list[list[int]] = []
        for i in phrase:
            if runs and labels[runs[-1][0]] == labels[i]:
                runs[-1].append(i)
            else:
                runs.append([i])
        if len(runs) == 1:
            continue

        anchors = [k for k in range(len(runs)) if _is_strong_run(words, runs, k)]
        if len(anchors) < 2:
            totals: dict[str | None, float] = {}
            for i in phrase:
                totals[labels[i]] = totals.get(labels[i], 0.0) + words[i].end - words[i].start
            winner = max(totals, key=lambda k: totals[k])
            for i in phrase:
                out[i] = winner
            continue
        # Несколько заметных кусков: короткие примыкают к ближайшему предыдущему заметному.
        for k, run in enumerate(runs):
            if k in anchors:
                continue
            previous = [a for a in anchors if a < k]
            source = runs[previous[-1] if previous else anchors[0]]
            for i in run:
                out[i] = labels[source[0]]
    return out


def _join_turn_words(words: Sequence[TimedWord]) -> str:
    """Склеивает слова одного говорящего без тире-маркеров начала реплики.

    Тире в начале или после конца предложения — разметка диалога распознавателем;
    у реплики одного человека она лишняя. Тире посреди фразы («это — дом») остаётся.
    """
    kept: list[str] = []
    for word in words:
        if word.text in _DASHES and (not kept or kept[-1].endswith(_SENTENCE_END)):
            continue
        kept.append(word.text)
    return " ".join(kept).strip()


def split_by_speaker(
    segments: Sequence[Segment],
    words: Sequence[Sequence[TimedWord]],
    turns: Sequence[SpeakerTurn],
) -> tuple[list[Segment], list[str | None]]:
    """Режет сегменты по смене говорящего на границах слов.

    Сегмент распознавателя (до ~22 с) часто содержит реплики обоих собеседников; метка
    на весь сегмент отдала бы чужое «Угу.» или вопрос не тому. Сегменты без слов
    размечаются целиком. Возвращает новые сегменты и сырые метки для них.
    """
    if len(segments) != len(words):
        raise ValueError("Число сегментов и списков слов не совпадает")
    # Фразы считаются по всему потоку слов: кусок распознавателя может кончиться
    # посреди фразы («остановились | у реки»).
    stream = [w for seg_words in words for w in seg_words]
    stream_labels = assign_speakers(
        [Segment(w.start + WORD_SPEAKER_SHIFT, w.end + WORD_SPEAKER_SHIFT, w.text) for w in stream],
        turns,
    )
    stream_labels = _phrase_labels(stream, stream_labels)
    out_segments: list[Segment] = []
    out_labels: list[str | None] = []
    position = 0
    for seg, seg_words in zip(segments, words, strict=True):
        if not seg_words:
            out_segments.append(seg)
            out_labels.extend(assign_speakers([seg], turns))
            continue
        labels = stream_labels[position : position + len(seg_words)]
        position += len(seg_words)
        groups: list[tuple[str | None, list[TimedWord]]] = []
        for word, label in zip(seg_words, labels, strict=True):
            if groups and groups[-1][0] == label:
                groups[-1][1].append(word)
            else:
                groups.append((label, [word]))
        for k, (label, group) in enumerate(groups):
            start = seg.start if k == 0 else max(seg.start, group[0].start)
            end = seg.end if k == len(groups) - 1 else min(seg.end, group[-1].end)
            text = _join_turn_words(group)
            if not text:
                continue
            out_segments.append(Segment(start, max(start, end), text))
            out_labels.append(label)
    return out_segments, out_labels


def merge_speaker_segments(
    segments: Sequence[Segment], speakers: Sequence[str]
) -> list[SpeakerParagraph]:
    """Склеивает подряд идущие сегменты одного говорящего в один абзац."""
    if len(segments) != len(speakers):
        raise ValueError("Число сегментов и меток говорящих не совпадает")
    paragraphs: list[SpeakerParagraph] = []
    for seg, speaker in zip(segments, speakers, strict=True):
        text = seg.text.strip()
        if not text:
            continue
        if paragraphs and paragraphs[-1].speaker == speaker:
            last = paragraphs[-1]
            paragraphs[-1] = SpeakerParagraph(
                last.start, max(last.end, seg.end), speaker, f"{last.text} {text}"
            )
        else:
            paragraphs.append(SpeakerParagraph(seg.start, seg.end, speaker, text))
    return paragraphs


def format_clock(seconds: float) -> str:
    total = int(max(0.0, seconds))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def paragraphs_to_txt(paragraphs: Sequence[SpeakerParagraph], header: str = "") -> str:
    body = "\n\n".join(f"[{format_clock(p.start)}] {p.speaker}: {p.text}" for p in paragraphs)
    return f"{header}\n\n{body}\n" if header else f"{body}\n"


def paragraphs_to_plain(paragraphs: Sequence[SpeakerParagraph]) -> str:
    return "\n\n".join(f"{p.speaker}: {p.text}" for p in paragraphs) + "\n"


def speaker_segments_to_srt(segments: Sequence[Segment], speakers: Sequence[str]) -> str:
    """SRT остаётся посегментным (короткие титры), с префиксом говорящего."""
    return "\n".join(
        f"{i}\n{ts_srt(s.start)} --> {ts_srt(s.end)}\n{speaker}: {s.text}\n"
        for i, (s, speaker) in enumerate(zip(segments, speakers, strict=True), 1)
    )


def stray_speaker_merges(
    durations: dict[str, float],
    embeddings: dict[str, Sequence[float]],
    *,
    max_share: float = STRAY_SPEAKER_MAX_SHARE,
    min_similarity: float = STRAY_SPEAKER_MIN_SIMILARITY,
) -> dict[str, str]:
    """Какие метки присоединить к другим: {осколок: куда}.

    Осколок — говорящий с долей речи меньше max_share, чей голосовой отпечаток похож
    (косинусное сходство ≥ min_similarity) на отпечаток более разговорчивого говорящего.
    Двух говорящих не сливаем никогда.
    """
    total = sum(durations.values())
    if total <= 0 or len(durations) <= 2:
        return {}

    def similarity(a: Sequence[float], b: Sequence[float]) -> float:
        norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0

    merges: dict[str, str] = {}
    for label in sorted(durations, key=lambda k: durations[k]):
        if len(durations) - len(merges) <= 2:
            break
        if durations[label] / total >= max_share or label not in embeddings:
            continue
        candidates = [
            (similarity(embeddings[label], embeddings[other]), other)
            for other in durations
            if other != label
            and other not in merges
            and other in embeddings
            and durations[other] > durations[label]
        ]
        if candidates:
            best, target = max(candidates)
            if best >= min_similarity:
                merges[label] = target
    return merges


def annotation_to_turns(annotation: Any) -> list[SpeakerTurn]:
    """pyannote.core.Annotation → список реплик, отсортированный по началу."""
    turns = [
        SpeakerTurn(float(seg.start), float(seg.end), str(label))
        for seg, _track, label in annotation.itertracks(yield_label=True)
        if seg.end > seg.start
    ]
    return sorted(turns, key=lambda t: (t.start, t.end))


@dataclass(frozen=True)
class SpeakerOutputs:
    txt: str
    plain: str
    srt: str
    speakers: list[str]


def render_with_speakers(
    segments: Sequence[Segment],
    turns: Sequence[SpeakerTurn],
    custom_names: Sequence[str] = (),
    header: str = "",
    raw_labels: Sequence[str | None] | None = None,
) -> SpeakerOutputs:
    speakers = label_segments(segments, turns, custom_names, raw_labels)
    paragraphs = merge_speaker_segments(segments, speakers)
    return SpeakerOutputs(
        txt=paragraphs_to_txt(paragraphs, header),
        plain=paragraphs_to_plain(paragraphs),
        srt=speaker_segments_to_srt(segments, speakers),
        speakers=speakers,
    )


# ── Запуск модели ────────────────────────────────────────────────────────────


def _disable_telemetry() -> None:
    # pyannote.audio 4 по умолчанию отправляет метрики на otel.pyannote.ai.
    # Для конфиденциальных записей отключаем это до импорта библиотеки.
    os.environ["PYANNOTE_METRICS_ENABLED"] = "false"


def _resolve_torch_device(device: str):
    import torch

    if device == "cpu" or (device == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if device == "auto":
        return torch.device("cuda")
    return torch.device(device)


def _speaker_embeddings(output: Any) -> dict[str, list[float]]:
    """Голосовые отпечатки по меткам; строки идут в порядке speaker_diarization.labels()."""
    embeddings = getattr(output, "speaker_embeddings", None)
    diarization = getattr(output, "speaker_diarization", None)
    if embeddings is None or diarization is None:
        return {}
    labels = diarization.labels()
    rows = [list(map(float, row)) for row in embeddings]
    if len(rows) != len(labels):
        return {}
    return dict(zip(labels, rows, strict=True))


def diarize_audio(
    audio_path: Path,
    options: DiarizationOptions,
    *,
    log: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    audio: Any = None,
) -> list[SpeakerTurn]:
    """Возвращает реплики без перекрытий (exclusive diarization) для сопоставления с текстом.

    audio — уже декодированный 16 кГц mono float32 numpy (если есть), чтобы не декодировать
    файл повторно.
    """

    def say(message: str) -> None:
        if log:
            log(message)

    if resolve_engine(options.engine) == NEMOTRON:
        from a2t_lib import nemotron

        if audio is None:
            from faster_whisper.audio import decode_audio

            audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
        return nemotron.diarize(audio, options, log=log, cancel_check=cancel_check)

    if not diarization_package_installed():
        raise RuntimeError(
            "Разделение по говорящим не установлено. Запустите setup_diarization.bat."
        )
    path = options.model_dir
    if not diarization_model_downloaded(path):
        raise RuntimeError(
            f"Модель разделения по говорящим не найдена в {path}. Запустите setup_diarization.bat."
        )

    _disable_telemetry()
    import torch
    from pyannote.audio import Pipeline

    try:
        from pyannote.audio.telemetry import set_telemetry_metrics

        set_telemetry_metrics(False)
    except Exception:
        pass

    if audio is None:
        from faster_whisper.audio import decode_audio

        audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)

    say("Разделение по говорящим: загрузка модели…")
    pipeline = Pipeline.from_pretrained(str(path))
    if pipeline is None:
        raise RuntimeError(f"Не удалось загрузить модель из {path}")
    device = _resolve_torch_device(options.device)
    pipeline.to(device)
    say(f"Разделение по говорящим на {device}…")

    last_step: list[str] = [""]

    def hook(step_name: str, _artifact: Any, file: Any = None, total=None, completed=None):
        if cancel_check and cancel_check():
            raise InterruptedError("Разделение по говорящим отменено")
        label = _STEP_LABELS.get(step_name, step_name)
        if label != last_step[0]:
            last_step[0] = label
            say(f"  · {label}")
        if options.progress:
            fraction = float(completed) / float(total) if total and completed is not None else 0.0
            options.progress(label, min(1.0, fraction))

    waveform = torch.from_numpy(audio).float().unsqueeze(0)
    kwargs: dict[str, Any] = {"hook": hook}
    if options.num_speakers:
        kwargs["num_speakers"] = int(options.num_speakers)
    else:
        kwargs["min_speakers"] = AUTO_MIN_SPEAKERS
        kwargs["max_speakers"] = AUTO_MAX_SPEAKERS
    output = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE}, **kwargs)

    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", output)
    if not options.num_speakers:
        merges = stray_speaker_merges(
            {label: annotation.label_duration(label) for label in annotation.labels()},
            _speaker_embeddings(output),
        )
        if merges:
            annotation = annotation.rename_labels(mapping=merges)
            say("Разделение по говорящим: короткие обрывки голоса присоединены к похожему")
    turns = annotation_to_turns(annotation)
    found = len({t.speaker for t in turns})
    say(f"Разделение по говорящим: найдено говорящих — {found}")

    del pipeline
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return turns


def diarization_turns(
    audio_path: Path,
    options: DiarizationOptions | None,
    *,
    log: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    audio: Any = None,
) -> list[SpeakerTurn] | None:
    """Реплики или None, если разделение выключено, не удалось или ничего не нашло.

    Сбой диаризации не должен стоить часа распознавания, поэтому ошибка только логируется.
    Отмена пробрасывается как InterruptedError.
    """
    if options is None or not options.enabled:
        return None
    try:
        turns = diarize_audio(audio_path, options, log=log, cancel_check=cancel_check, audio=audio)
    except InterruptedError:
        raise
    except Exception as exc:
        if log:
            reason = str(exc).strip() or type(exc).__name__
            log(f"Разделение по говорящим не выполнено: {reason}. Текст сохранён без него.")
        return None
    if not turns:
        if log:
            log("Разделение по говорящим: реплики не найдены, текст сохранён без него.")
        return None
    return turns


def apply_diarization(
    audio_path: Path,
    segments: Sequence[Segment],
    options: DiarizationOptions | None,
    *,
    header: str = "",
    log: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    audio: Any = None,
) -> SpeakerOutputs | None:
    """Хук для движков: None — писать обычный транскрипт."""
    if not segments:
        return None
    turns = diarization_turns(audio_path, options, log=log, cancel_check=cancel_check, audio=audio)
    if turns is None:
        return None
    return render_with_speakers(segments, turns, options.speaker_names, header)


# ── Однократная загрузка модели (setup_diarization.bat) ──────────────────────


def _download_cli() -> int:
    import getpass

    target = default_model_dir()
    if diarization_model_downloaded(target):
        print(f"Модель уже загружена: {target}")
        return 0
    print(
        "Модель pyannote/speaker-diarization-community-1 распространяется бесплатно\n"
        "(лицензия CC-BY-4.0), но для скачивания нужен бесплатный аккаунт Hugging Face:\n"
        "  1. Зарегистрируйтесь на https://huggingface.co\n"
        f"  2. Откройте https://huggingface.co/{DIARIZATION_REPO}\n"
        "     и нажмите «Agree and access repository».\n"
        "  3. Создайте токен с правом Read: https://huggingface.co/settings/tokens\n"
        "Токен нужен только сейчас: он не сохраняется, а записи никуда не отправляются.\n"
        "После загрузки разделение по говорящим работает без интернета.\n"
    )
    token = os.environ.get("HF_TOKEN") or getpass.getpass("Вставьте токен (ввод скрыт): ").strip()
    try:
        path = download_model(token or None, target)
    except Exception as exc:
        name = type(exc).__name__
        if name in {"GatedRepoError", "RepositoryNotFoundError"} or "401" in str(exc):
            print(
                "\nДоступ не получен. Проверьте, что условия модели приняты на её странице "
                "и токен скопирован полностью."
            )
        else:
            print(f"\nОшибка загрузки: {exc}")
        return 1
    print(f"\nМодель сохранена: {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["download"]:
        return _download_cli()
    print("Использование: python -m a2t_lib.diarize download")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
