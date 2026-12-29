"""Что делают фоновые задания. Тяжёлые библиотеки подключаются только здесь, при запуске."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from a2t_lib.jobs import CANCELLED, DONE, ERROR, RUNNING, Handler, JobContext, JobError

# Доля хода работы, которую занимает распознавание, если потом делятся голоса.
RECOGNITION_SHARE = 0.85


def _optional_path(value: Any) -> Path | None:
    return Path(value) if value else None


def weights_mb(names: list[str]) -> list[int]:
    from a2t_lib.models import find_model

    found = [find_model(name) for name in names if name]
    return [model.size_mb for model in found if model is not None]


def _diarization(params: dict[str, Any], report: Callable[[str, float], None] | None) -> Any:
    from a2t_lib.diarize import DiarizationOptions

    number = params.get("num_speakers")
    return DiarizationOptions(
        enabled=True,
        num_speakers=int(number) if number else None,
        speaker_names=tuple(params.get("speaker_names") or ()),
        engine=str(params.get("diarizer") or "auto"),
        progress=report,
    )


def _transcribe_russian(job: JobContext, audio: Path, report: Callable[[float, str], None]) -> Path:
    from a2t_lib.accuracy import transcribe_high_accuracy

    params = job.params
    diarize = bool(params.get("diarize"))
    share = RECOGNITION_SHARE if diarize else 1.0
    options = (
        _diarization(params, lambda label, done: report(share + (1 - share) * done, label))
        if diarize
        else None
    )
    paths = transcribe_high_accuracy(
        audio,
        output_dir=_optional_path(params.get("output_dir")),
        corrections_path=_optional_path(params.get("corrections")),
        primary_model_name=params["primary"],
        verify_model_name=params["verify"],
        voter_names=params.get("voters") or [],
        arbiter_model_name=params.get("arbiter"),
        dictionary_path=_optional_path(params.get("dictionary")),
        diarization=options,
        progress=lambda done, total, _s: report(share * done / total, f"фрагмент {done}/{total}"),
        log=job.log,
        cancel_check=job.cancelled,
    )
    return paths["txt"]


def _transcribe_whisper(job: JobContext, audio: Path, report: Callable[[float, str], None]) -> Path:
    from a2t_lib.config import TranscribeConfig
    from a2t_lib.engine import transcribe_file

    params = job.params
    # Тонкая настройка из окна программы; decode — параметры самого распознавания.
    extra = dict(params.get("whisper") or {})
    decode = dict(extra.pop("decode", None) or {})
    config = TranscribeConfig.from_preset(
        audio,
        params.get("preset") or "safe",
        output_dir=_optional_path(params.get("output_dir")),
        language=params.get("language") or "ru",
        initial_prompt=params.get("prompt") or "",
        hotwords=params.get("hotwords") or "",
        **extra,
    )
    config.params = replace(config.params, **decode)
    diarize = bool(params.get("diarize"))
    share = RECOGNITION_SHARE if diarize else 1.0
    length = [0.0]

    def progress(seconds: float, _snippet: str) -> None:
        if seconds < 0:
            length[0] = -seconds
        elif length[0]:
            report(share * min(1.0, seconds / length[0]), "распознавание")

    paths = transcribe_file(
        config,
        log=job.log,
        progress=progress,
        cancel_check=job.cancelled,
        diarization=_diarization(params, lambda label, done: report(share, label))
        if diarize
        else None,
        dictionary_path=_optional_path(params.get("dictionary")),
    )
    return paths["final_txt"]


def output_txt(params: dict[str, Any], audio: Path) -> Path:
    """Куда ляжет расшифровка этой записи."""
    folder = _optional_path(params.get("output_dir")) or audio.parent
    suffix = "_final.txt" if params.get("mode") == "whisper" else "_high_accuracy.txt"
    return folder / f"{audio.stem}{suffix}"


def run_transcribe(job: JobContext) -> None:
    from a2t_lib.document import backup
    from a2t_lib.hardware import memory_needed_mb

    params = job.params
    whisper = params.get("mode") == "whisper"
    wait_gpu = bool(params.get("wait_gpu", True))
    if whisper:
        from a2t_lib.config import PRESETS

        extra = params.get("whisper") or {}
        names = [extra.get("model") or PRESETS[params.get("preset") or "safe"]["model"]]
        wait_gpu = wait_gpu and extra.get("device") != "cpu"
    else:
        names = [params["primary"], params["verify"], *(params.get("voters") or [])]
    need = memory_needed_mb(weights_mb(names))
    files = job.state.get("files") or [
        {"audio": path, "status": "pending"} for path in params["audio"]
    ]
    job.update(files=files)
    run_one = _transcribe_whisper if whisper else _transcribe_russian
    lock = job.wait_turn(need, wait_gpu=wait_gpu)
    try:
        for number, item in enumerate(files):
            if item["status"] == DONE:  # продолжение после перерыва
                continue
            audio = Path(item["audio"])
            item.update(status=RUNNING, error="")
            job.update(files=files)
            job.log(f"{audio.name}: начало")

            def report(
                done: float, phase: str = "", number: int = number, name: str = audio.name
            ) -> None:
                prefix = f"{name}: " if len(files) > 1 else ""
                job.progress((number + min(1.0, done)) / len(files), prefix + phase)

            try:
                if output_txt(params, audio).is_file():
                    backup(output_txt(params, audio), name="before-rerun")
                txt = run_one(job, audio, report)
            except InterruptedError:
                item["status"] = CANCELLED
                job.update(files=files)
                raise
            except Exception as exc:
                # Одна битая запись не должна останавливать остальные.
                item.update(status=ERROR, error=str(exc).strip() or type(exc).__name__)
                job.log(f"{audio.name}: ошибка: {item['error']}")
                job.update(files=files)
                continue
            item.update(status=DONE, txt=str(txt))
            job.update(files=files)
    finally:
        lock.release()
    failed = [item for item in files if item["status"] == ERROR]
    if failed:
        first = f"{Path(failed[0]['audio']).name}: {failed[0]['error']}"
        raise JobError(first if len(files) == 1 else f"Не удалось {len(failed)}: {first}")


def run_speakers(job: JobContext) -> None:
    from a2t_lib.accuracy import redo_speakers
    from a2t_lib.document import backup
    from a2t_lib.models import ensure_model

    params = job.params
    txt, audio = Path(params["transcript"]), Path(params["audio"])
    options = _diarization(params, lambda label, done: job.progress(done, label))
    if options.engine == "nemotron":
        ensure_model("nemotron", log=job.log, cancel_check=job.cancelled)
    lock = job.wait_turn(2_500, wait_gpu=bool(params.get("wait_gpu", True)))
    try:
        backup(txt, name="before-speakers")
        paths = redo_speakers(
            audio,
            txt,
            options,
            dictionary_path=_optional_path(params.get("dictionary")),
            corrections_path=_optional_path(params.get("corrections")),
            log=job.log,
            cancel_check=job.cancelled,
        )
    finally:
        lock.release()
    job.update(txt=str(paths["txt"]))


def _phrases(words: list[tuple[str, float, float]], start: float) -> list[dict[str, Any]]:
    """Слова модели → короткие куски со временем: точнее, чем один текст на 20 секунд."""
    out: list[dict[str, Any]] = []
    for text, begin, end in words:
        last = out[-1] if out else None
        if last and len(last["text"].split()) < 6 and start + begin - last["end"] < 0.6:
            last["text"] += f" {text}"
            last["end"] = round(start + end, 2)
        else:
            out.append(
                {"start": round(start + begin, 2), "end": round(start + end, 2), "text": text}
            )
    return out


def _gigaam_opinion(job: JobContext, name: str, audio: Any) -> list[dict[str, Any]]:
    from a2t_lib.accuracy import (
        _transcribe_batch,
        build_speech_chunks,
        default_batch_size,
        level_audio,
        load_gigaam,
    )

    model = load_gigaam(name)
    chunks = build_speech_chunks(audio)
    levelled = level_audio(audio)
    size = default_batch_size(model)
    segments: list[dict[str, Any]] = []
    for first in range(0, len(chunks), size):
        if job.cancelled():
            raise InterruptedError("Второе мнение отменено")
        group = chunks[first : first + size]
        cuts = [levelled[c.start_sample : c.end_sample] for c in group]
        results = _transcribe_batch(model, cuts, word_timestamps=True)
        for chunk, result in zip(group, results, strict=True):
            if result.words:
                segments += _phrases(list(result.words), chunk.start)
            elif result.text:
                segments.append({"start": chunk.start, "end": chunk.end, "text": result.text})
        job.progress((first + len(group)) / len(chunks), f"фрагмент {first + len(group)}")
    return segments


def _whisper_opinion(job: JobContext, name: str, audio: Any) -> list[dict[str, Any]]:
    from a2t_lib.accuracy import level_audio
    from a2t_lib.config import TranscribeConfig, whisper_language
    from a2t_lib.engine import load_model

    config = TranscribeConfig(audio_path=Path("."), model=name, compute_type="float16")
    model = load_model(config, job.log)
    # Без контекста прошлых фраз и без VAD: так Whisper не зацикливается и не теряет
    # тихие ответы; повторы на тишине видны по расхождению с другими моделями.
    segments, info = model.transcribe(
        level_audio(audio),
        language=whisper_language(job.params.get("language") or "ru"),
        beam_size=5,
        initial_prompt=job.params.get("prompt") or None,
        condition_on_previous_text=False,
        vad_filter=False,
    )
    out: list[dict[str, Any]] = []
    for segment in segments:
        if job.cancelled():
            raise InterruptedError("Второе мнение отменено")
        text = segment.text.strip()
        if text:
            out.append(
                {"start": round(segment.start, 2), "end": round(segment.end, 2), "text": text}
            )
        job.progress(segment.end / max(1.0, info.duration), "распознавание")
    return out


def run_opinion(job: JobContext) -> None:
    """Вся запись ещё одной моделью: её слова видны рядом с текстом в расхождениях."""
    from faster_whisper.audio import decode_audio

    from a2t_lib.hardware import memory_needed_mb
    from a2t_lib.hypotheses import RunData, data_path, load_data, save_data
    from a2t_lib.models import ensure_model, find_model

    params = job.params
    name = str(params["model"])
    txt, audio_path = Path(params["transcript"]), Path(params["audio"])
    info = find_model(name)
    if info is None or info.source not in ("gigaam", "whisper"):
        raise JobError(f"Модель {name!r} не умеет давать второе мнение.")
    ensure_model(name, log=job.log, cancel_check=job.cancelled)
    lock = job.wait_turn(memory_needed_mb([info.size_mb]), wait_gpu=params.get("wait_gpu", True))
    try:
        job.log(f"{audio_path.name}: слушает {info.title}")
        samples = decode_audio(str(audio_path), sampling_rate=16_000)
        listen = _gigaam_opinion if info.source == "gigaam" else _whisper_opinion
        segments = listen(job, name, samples)
    finally:
        lock.release()
    # Файл перечитывается в конце: пока шла работа, его могли дополнить.
    target = data_path(txt)
    data = load_data(target) or RunData(audio=audio_path.name)
    data.opinions[name] = segments
    save_data(target, data)
    job.log(f"Готово: {len(segments)} фраз")
    job.update(txt=str(txt))


def run_download(job: JobContext) -> None:
    from a2t_lib.models import download_model, find_model

    names = [str(name) for name in job.params["models"]]
    sizes = weights_mb(names)
    total = sum(sizes) or 1
    before = 0
    job.update(status=RUNNING)
    for name in names:
        info = find_model(name)
        if info is None:
            raise JobError(f"Неизвестная модель {name!r}")
        job.log(f"Загрузка {info.title}, около {info.size_mb} МБ")
        download_model(
            name,
            progress=lambda done, _all, base=before, title=info.title: job.progress(
                (base + done) / total, f"{title}: {done:.0f} МБ"
            ),
            cancel_check=job.cancelled,
        )
        before += info.size_mb


def run_summary(job: JobContext) -> None:
    """Черновик резюме локальной моделью через Ollama."""
    from a2t_lib.summary import (
        INSTALL_HINT,
        OllamaClient,
        OllamaUnavailable,
        load_template,
        render_summary,
        save_summary,
        summarize_transcript,
    )

    params = job.params
    txt, model = Path(params["transcript"]), str(params["model"])

    def report(done: int, total: int, label: str) -> None:
        job.log(label)
        job.progress(done / total if total else 0.0, label)

    lock = job.wait_turn(0, wait_gpu=False)
    try:
        body = summarize_transcript(
            txt.read_text(encoding="utf-8"),
            client=OllamaClient(),
            model=model,
            num_ctx=int(params["num_ctx"]),
            template=load_template(),
            progress=report,
            cancel_check=job.cancelled,
        )
    except OllamaUnavailable as exc:
        raise JobError(INSTALL_HINT.format(model=model)) from exc
    finally:
        lock.release()
    text = render_summary(body, source_name=txt.name, model=model, when=datetime.now())
    saved = save_summary(txt, text)
    job.update(txt=str(txt), summary=str(saved[-1]))


HANDLERS: dict[str, Handler] = {
    "transcribe": run_transcribe,
    "summary": run_summary,
    "speakers": run_speakers,
    "opinion": run_opinion,
    "download": run_download,
}
