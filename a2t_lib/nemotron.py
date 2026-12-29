"""Разделение голосов моделью NVIDIA Nemotron 3 Diarization (до 8 говорящих).

Модель каждые 10 мс выдаёт вероятность речи для каждого из восьми голосов; голоса
нумеруются по первому появлению. Веса открыты и скачиваются без токена Hugging Face,
запись никуда не отправляется. Перевод вероятностей в реплики — чистая функция.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from a2t_lib.diarize import SAMPLE_RATE, DiarizationOptions, SpeakerTurn, _resolve_torch_device
from a2t_lib.models import ensure_model, find_model, model_path

MODEL_ID = "nemotron"
FRAME_S = 0.01
THRESHOLD = 0.5
# Голос с долей речи меньше этой в автоматическом режиме — случайный обрывок.
STRAY_MAX_SHARE = 0.01
STRAY_MAX_SECONDS = 3.0
# Пауза короче этой внутри речи одного человека не разрывает реплику.
MERGE_GAP_S = 0.3
MIN_TURN_S = 0.08

# Параметры спектра из processor_config.json модели.
N_FFT = 512
HOP = 160
WIN = 400
N_MELS = 128
PREEMPHASIS = 0.97
LOG_GUARD = 2.0**-24
# Спектр длинной записи считается кусками, чтобы не держать гигабайты разом.
FEATURE_BLOCK_FRAMES = 30_000


def log_mel(audio: Any) -> tuple[Any, Any]:
    """Признаки (1, кадры, 128) и маска — как у NemotronAsrStreamingFeatureExtractor.

    Штатный обработчик transformers требует librosa ради одной таблицы мел-фильтров;
    torchaudio уже установлен вместе с GigaAM и строит ту же таблицу.
    """
    import numpy as np
    import torch
    from torchaudio.functional import melscale_fbanks

    wave = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    wave = torch.cat([wave[:1], wave[1:] - PREEMPHASIS * wave[:-1]])
    padded = torch.nn.functional.pad(wave, (N_FFT // 2, N_FFT // 2))
    frames = 1 + len(wave) // HOP
    window = torch.hann_window(WIN, periodic=False)
    filters = melscale_fbanks(
        N_FFT // 2 + 1,
        0.0,
        SAMPLE_RATE / 2,
        N_MELS,
        SAMPLE_RATE,
        norm="slaney",
        mel_scale="slaney",
    )
    blocks = []
    for first in range(0, frames, FEATURE_BLOCK_FRAMES):
        last = min(first + FEATURE_BLOCK_FRAMES, frames)
        part = padded[first * HOP : (last - 1) * HOP + N_FFT]
        spectrum = torch.stft(
            part[None], N_FFT, HOP, WIN, window=window, center=False, return_complex=True
        )
        power = spectrum.real.square() + spectrum.imag.square()
        blocks.append(torch.log(power[0].T @ filters + LOG_GUARD))
    features = torch.cat(blocks)[None]
    mask = (torch.arange(frames) < len(wave) // HOP)[None]
    return features * mask[..., None], mask


def turns_from_probabilities(
    probabilities: Any,
    *,
    num_speakers: int | None = None,
    frame_s: float = FRAME_S,
    threshold: float = THRESHOLD,
) -> list[SpeakerTurn]:
    """Вероятности (кадры, голоса) → реплики без перекрытий.

    num_speakers — сколько голосов оставить (самые разговорчивые). Речь лишнего голоса
    достаётся тому, кого модель в эти же моменты считала вторым по вероятности.
    """
    import numpy as np

    probs = np.asarray(probabilities, dtype=np.float32)
    if probs.ndim != 2 or not probs.size:
        return []
    active = probs > threshold
    spoken = active.sum(axis=0).astype(np.float64)
    total = float(spoken.sum())
    if not total:
        return []
    order = [int(c) for c in np.argsort(-spoken, kind="stable") if spoken[c]]
    if num_speakers:
        kept = order[: max(1, num_speakers)]
    else:
        kept = [
            c
            for c in order
            if spoken[c] / total >= STRAY_MAX_SHARE or spoken[c] * frame_s >= STRAY_MAX_SECONDS
        ] or order[:1]

    scores = probs.copy()
    for channel in (c for c in order if c not in kept):
        moments = active[:, channel]
        heir = max(kept, key=lambda k: float(probs[moments, k].mean()))
        scores[:, heir] = np.maximum(scores[:, heir], np.where(moments, probs[:, channel], 0.0))
    kept = sorted(kept)
    best = scores[:, kept]
    labels = np.where(best.max(axis=1) > threshold, best.argmax(axis=1), -1)

    edges = np.flatnonzero(np.diff(labels)) + 1
    bounds = [0, *edges.tolist(), len(labels)]
    runs = [
        (int(labels[a]), a * frame_s, b * frame_s)
        for a, b in zip(bounds, bounds[1:], strict=False)
        if labels[a] >= 0 and (b - a) * frame_s >= MIN_TURN_S
    ]
    merged: list[tuple[int, float, float]] = []
    for speaker, start, end in runs:
        if merged and merged[-1][0] == speaker and start - merged[-1][2] <= MERGE_GAP_S:
            merged[-1] = (speaker, merged[-1][1], end)
        else:
            merged.append((speaker, start, end))
    return [
        SpeakerTurn(round(start, 3), round(end, 3), f"SPEAKER_{speaker:02d}")
        for speaker, start, end in merged
    ]


def speaker_probabilities(
    model: Any,
    audio: Any,
    *,
    progress: Callable[[float], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Any:
    """Прогоняет запись через модель и возвращает вероятности (кадры, голоса) в numpy."""
    import torch

    features, mask = log_mel(audio)
    device = next(model.parameters()).device
    config = model.config
    chunk = config.chunk_length * config.audio_config.subsampling_factor
    steps = max(1, math.ceil(features.shape[1] / chunk))
    done = [0]

    def tick(*_args: Any) -> None:
        # Модель сама режет запись на куски; крючок срабатывает после каждого.
        if cancel_check and cancel_check():
            raise InterruptedError("Разделение по говорящим отменено")
        done[0] += 1
        if progress:
            progress(min(1.0, done[0] / steps))

    hook = model.model.register_forward_hook(tick)
    try:
        with torch.inference_mode():
            logits = model(
                input_features=features.to(device), attention_mask=mask.to(device)
            ).logits
    finally:
        hook.remove()
    return (logits[0].float().sigmoid() * mask[0, : logits.shape[1], None].to(device)).cpu().numpy()


def load(device: str = "auto") -> Any:
    """Модель из локального кэша: после загрузки весов интернет не нужен."""
    import torch
    from transformers import AutoModelForAudioFrameClassification

    info = find_model(MODEL_ID)
    path = model_path(info) if info else None
    if path is None:
        raise RuntimeError("Модель Nemotron 3 Diarization не скачана")
    model = AutoModelForAudioFrameClassification.from_pretrained(str(path), dtype=torch.float32)
    return model.to(_resolve_torch_device(device)).eval()


def diarize(
    audio: Any,
    options: DiarizationOptions,
    *,
    log: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> list[SpeakerTurn]:
    """Реплики без перекрытий; интерфейс тот же, что у pyannote в a2t_lib.diarize."""

    def say(message: str) -> None:
        if log:
            log(message)

    ensure_model(MODEL_ID, log=log, cancel_check=cancel_check)
    say("Разделение по говорящим (Nemotron 3): загрузка модели…")
    model = load(options.device)
    device = next(model.parameters()).device
    say(f"Разделение по говорящим на {device}…")
    report = options.progress
    probabilities = speaker_probabilities(
        model,
        audio,
        progress=(lambda done: report("голоса", done)) if report else None,
        cancel_check=cancel_check,
    )
    del model
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()
    turns = turns_from_probabilities(probabilities, num_speakers=options.num_speakers)
    say(f"Разделение по говорящим: найдено говорящих — {len({t.speaker for t in turns})}")
    return turns
