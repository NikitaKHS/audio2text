"""API команд: один список для терминала (a2t.py) и сервера MCP.

Команды возвращают короткий текст, а не JSON: длинную расшифровку так проще читать по частям.
Всё тяжёлое идёт фоновыми заданиями, поэтому команды отвечают сразу и не подключают PyTorch.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

from a2t_lib import document, jobs
from a2t_lib.config import PRESETS
from a2t_lib.diarize import (
    ENGINES,
    clean_names,
    engine_problem,
    format_clock,
    resolve_engine,
)
from a2t_lib.dictionary import load_dictionary
from a2t_lib.document import Document, DocumentError, open_document, parse_numbers, parse_time
from a2t_lib.hypotheses import (
    VOTER_ROLES,
    final_stream,
    lost_phrases,
    short_tags,
    spread_words,
)
from a2t_lib.jobs import JobError
from a2t_lib.models import (
    CUSTOM_PROFILE,
    DEFAULT_PROFILE,
    MODELS,
    PROFILES,
    ROLE_TITLES,
    Profile,
    find_model,
    find_profile,
    is_downloaded,
    missing_models,
    model_title,
    package_problem,
)
from a2t_lib.settings import load_settings
from a2t_lib.transcript_io import AUDIO_EXTENSIONS
from a2t_lib.workspace import PROJECT_ROOT

VERSION = "3.0.0"
MAX_WAIT_S = 1_500


class ApiError(ValueError):
    """Ошибка с понятным текстом: что не так и что сделать."""


# ── Общее ────────────────────────────────────────────────────────────────────


def _file(path: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ApiError(f"Файл не найден: {resolved}")
    return resolved


def _minutes(seconds: float) -> str:
    return format_clock(seconds) if seconds >= 60 else f"{seconds:.0f} с"


def _speakers_count(value: Any) -> int | None:
    if value in (None, "", "auto", 0):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ApiError(f"speakers: число говорящих или auto, а не {value!r}") from None
    if not 1 <= number <= 8:
        raise ApiError("speakers: от 1 до 8 или auto")
    return number


def _diarizer(value: str) -> str:
    engine = resolve_engine(value or "auto")
    problem = engine_problem(engine)
    if problem:
        raise ApiError(f"Разделение голосов недоступно. {problem}")
    return engine


def _dictionary(value: str) -> str:
    """Словарь замен: указанный или выбранный в окне программы."""
    path = value or load_settings().get("dictionary_path") or ""
    if not path:
        return ""
    if not Path(path).expanduser().is_file():
        if value:
            raise ApiError(f"Словарь замен не найден: {path}")
        return ""
    resolved = Path(path).expanduser().resolve()
    try:
        load_dictionary(resolved)
    except (OSError, ValueError) as exc:
        raise ApiError(str(exc)) from None
    return str(resolved)


def _started(job: dict[str, Any], note: str = "") -> str:
    lines = [
        f"Задание {job['id']} запущено: {job['title']}.",
        f"Ход работы: jobs id={job['id']} (wait=600 — дождаться окончания).",
    ]
    return "\n".join([*lines, note] if note else lines)


# ── Состояние и модели ───────────────────────────────────────────────────────


def status() -> str:
    from a2t_lib import listener
    from a2t_lib.accuracy import accuracy_installed
    from a2t_lib.hardware import gpu_busy_reason, gpu_load

    lines = [f"audio2text {VERSION} · {PROJECT_ROOT}"]
    load = gpu_load()
    if load is None:
        lines.append("Видеокарта NVIDIA не найдена: модели пойдут на процессоре, медленно.")
    else:
        reason = gpu_busy_reason(load=load)
        lines.append(
            f"Видеокарта: загрузка {load.utilization}%, свободно "
            f"{load.memory_free_mb / 1024:.1f} из {load.memory_total_mb / 1024:.1f} ГБ — "
            + (f"занята ({reason})" if reason else "свободна")
        )
    lines.append(
        "Русский режим: "
        + ("установлен" if accuracy_installed() else "нет, запустите setup_accuracy.bat")
    )
    for engine, title in ENGINES.items():
        problem = engine_problem(engine)
        chosen = " (по умолчанию)" if resolve_engine() == engine and not problem else ""
        lines.append(f"Разделение голосов, {title}: {problem or 'готово'}{chosen}")
    lines.append("Наборы моделей (profile):")
    for profile in PROFILES:
        missing = missing_models(profile.models)
        size = sum(model.size_mb for model in missing)
        need = f" Докачает {size} МБ." if missing else ""
        mark = " (по умолчанию)" if profile.id == default_set().id else ""
        lines.append(f"  {profile.id}{mark}: {profile.title}. {profile.note}{need}")
    if default_set().id == CUSTOM_PROFILE:
        chosen = " + ".join(model_title(name) for name in default_set().models)
        lines.append(f"  По умолчанию свой набор пользователя: {chosen}")
    held = listener.loaded_models()
    if held:
        lines.append(f"Прослушивание держит в памяти: {', '.join(held)} (listen release=true)")
    active = jobs.list_jobs(active_only=True)
    lines.append("Заданий сейчас нет." if not active else "Задания:")
    lines += [f"  {_job_line(job)}" for job in active]
    return "\n".join(lines)


def default_set() -> Profile:
    """Набор, выбранный в окне программы, вместе с ручным выбором и дообученной моделью."""
    saved = load_settings()
    primary = str(saved.get("primary_model") or "")
    name = str(saved.get("profile") or "")
    chosen = find_profile(name) or find_profile(DEFAULT_PROFILE)
    assert chosen is not None
    if name == CUSTOM_PROFILE and primary and saved.get("verify_model"):
        voters = tuple(str(voter) for voter in saved.get("voters") or ())
        return Profile(name, "Свой набор", primary, str(saved["verify_model"]), voters, "")
    if primary.endswith(".ckpt") and Path(primary).is_file():
        return replace(chosen, primary=primary)
    return chosen


def models(download: Sequence[str] = ()) -> str:
    if download:
        for name in download:
            info = find_model(name)
            if info is None:
                raise ApiError(
                    f"Нет модели {name!r}. Есть: {', '.join(model.id for model in MODELS)}"
                )
            if info.gated and not is_downloaded(name):
                raise ApiError(
                    f"{info.title}: нужен личный токен Hugging Face. Пользователь запускает "
                    "setup_diarization.bat и вводит его сам."
                )
        missing = missing_models(list(download))
        if not missing:
            return "Эти модели уже скачаны."
        size = sum(model.size_mb for model in missing)
        job = jobs.start(
            "download",
            {"models": [model.id for model in missing]},
            title=", ".join(model.title for model in missing),
        )
        return _started(job, f"Нужно скачать около {size} МБ.")
    lines = []
    for model in MODELS:
        state = "скачана" if is_downloaded(model.id) else "не скачана"
        roles = ", ".join(ROLE_TITLES[role] for role in model.roles)
        problem = package_problem(model)
        lines.append(
            f"{model.id} · {model.title} · {model.size_mb} МБ · {state} · {roles}\n"
            f"    {model.note}" + (f" {problem}" if problem else "")
        )
    return "\n".join(lines)


# ── Расшифровка и задания ────────────────────────────────────────────────────


def _audio_files(paths: Sequence[str]) -> list[Path]:
    from a2t_lib.batch import ordered_files

    found: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            found += [p for p in path.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS]
        elif not path.is_file():
            raise ApiError(f"Файл не найден: {path}")
        elif path.suffix.lower() not in AUDIO_EXTENSIONS:
            raise ApiError(f"{path.name}: не похоже на аудио или видео")
        else:
            found.append(path)
    if not found:
        raise ApiError("Записей не найдено.")
    return ordered_files(found)


@dataclass(frozen=True)
class Plan:
    """Проверенный запуск расшифровки: осталось создать задание."""

    params: dict[str, Any]
    models: tuple[str, ...]
    # Расшифровки, которые новый прогон заменит.
    existing: tuple[Path, ...]


def plan_transcription(
    files: Sequence[Path],
    *,
    profile: str = "",
    speakers: Any = "auto",
    names: Sequence[str] = (),
    diarize: bool = True,
    diarizer: str = "auto",
    output_dir: str = "",
    dictionary: str = "",
    corrections: str = "",
    llm_check: bool = False,
    llm_model: str = "",
    primary: str = "",
    verify: str = "",
    voters: Sequence[str] = (),
    mode: str = "russian",
    language: str = "ru",
    preset: str = "safe",
    prompt: str = "",
    hotwords: str = "",
    whisper: dict[str, Any] | None = None,
    wait_gpu: bool = True,
) -> Plan:
    """Общая проверка для команд, окна и бота: ошибка видна сразу, а не через час."""
    from a2t_lib.job_handlers import output_txt

    params: dict[str, Any] = {
        "audio": [str(path) for path in files],
        "mode": mode,
        "diarize": diarize,
        "num_speakers": _speakers_count(speakers),
        "speaker_names": clean_names(names),
        "output_dir": str(Path(output_dir).expanduser().resolve()) if output_dir else "",
        "dictionary": _dictionary(dictionary),
        "corrections": str(_file(corrections)) if corrections else "",
        "wait_gpu": wait_gpu,
    }
    if diarize:
        params["diarizer"] = _diarizer(diarizer)
    if mode == "whisper":
        params |= {
            "preset": preset,
            "language": language,
            "prompt": prompt,
            "hotwords": hotwords,
            "whisper": dict(whisper or {}),
        }
        used = [str(params["whisper"].get("model") or PRESETS[preset]["model"])]
    else:
        from a2t_lib.arbiter import DEFAULT_ARBITER_MODEL

        chosen = find_profile(profile) if profile else default_set()
        if chosen is None:
            raise ApiError(f"Нет набора {profile!r}. Есть: {', '.join(p.id for p in PROFILES)}")
        primary, verify = primary or chosen.primary, verify or chosen.verify
        # Модель, которая уже слушает, второго голоса не получает.
        extra = [v for v in dict.fromkeys(voters or chosen.voters) if v not in (primary, verify)]
        if len(extra) > len(VOTER_ROLES):
            raise ApiError(f"Дополнительных голосов может быть не больше {len(VOTER_ROLES)}.")
        for name in (primary, verify, *extra):
            info = find_model(name)
            if info is None and not Path(name).expanduser().is_file():
                raise ApiError(f"Нет модели {name!r}: ни в списке models, ни файла .ckpt")
            if info and (problem := package_problem(info)):
                raise ApiError(f"{info.title}: {problem}")
        arbiter = (llm_model or DEFAULT_ARBITER_MODEL) if llm_check else None
        params |= {"primary": primary, "verify": verify, "voters": extra, "arbiter": arbiter}
        used = [primary, verify, *extra, *([arbiter] if arbiter else [])]
    existing = tuple(txt for path in files if (txt := output_txt(params, path)).is_file())
    return Plan(params, tuple(used), existing)


def transcribe(audio: Sequence[str], overwrite: bool = False, **options: Any) -> str:
    files = _audio_files(audio)
    plan = plan_transcription(files, **options)
    if plan.existing and not overwrite:
        listing = "\n".join(f"  {path}" for path in plan.existing)
        raise ApiError(
            f"Расшифровка уже есть, в ней могут быть правки:\n{listing}\n"
            "Новый прогон её заменит (прежняя останется в .history): overwrite=true. "
            "Чтобы только заново разделить голоса, используйте speakers."
        )
    title = files[0].name if len(files) == 1 else f"{files[0].name} и ещё {len(files) - 1}"
    job = jobs.start("transcribe", plan.params, title=title)
    notes = "Модели: " + " + ".join(model_title(name) for name in plan.models) + "."
    size = sum(model.size_mb for model in missing_models(list(plan.models)))
    if size:
        notes += f" Сначала докачаются модели, около {size} МБ."
    return _started(job, notes)


def _job_line(job: dict[str, Any]) -> str:
    kind = jobs.KIND_TITLES.get(job["kind"], job["kind"])
    parts = [job["id"], kind, job["title"], job["status_title"]]
    if job["status"] == jobs.RUNNING:
        parts[-1] += f" {job.get('progress', 0):.0%}"
    if job.get("phase"):
        parts.append(job["phase"])
    return " · ".join(parts)


def show_jobs(id: str = "", wait: int = 0, cancel: bool = False, resume: bool = False) -> str:
    if not id:
        if cancel or resume:
            raise ApiError("Укажите id задания.")
        found = jobs.list_jobs()
        return "\n".join(_job_line(job) for job in found) or "Заданий ещё не было."
    if resume:
        return _started(jobs.resume(id))
    if cancel:
        jobs.cancel(id)
    job = jobs.status(id)
    deadline = time.monotonic() + min(max(0, wait), MAX_WAIT_S)
    while job["status"] in jobs.ACTIVE and time.monotonic() < deadline:
        time.sleep(1.0)
        job = jobs.status(id)
    lines = [_job_line(job)]
    if job.get("error"):
        lines.append(f"Ошибка: {job['error']}")
    for item in job.get("files") or ():
        name = Path(item["audio"]).name
        detail = item.get("txt") or item.get("error") or ""
        lines.append(
            f"  {name}: {jobs.STATUS_TITLES.get(item['status'], 'ждёт')} {detail}".rstrip()
        )
    if job.get("txt"):
        lines.append(f"Результат: {job['txt']}")
    if job["log"]:
        lines += ["Журнал:", *(f"  {line}" for line in job["log"])]
    return "\n".join(lines)


# ── Чтение ───────────────────────────────────────────────────────────────────


def _header(doc: Document) -> str:
    return f"{doc.path.name} · ревизия {doc.revision} · реплик {len(doc.entries)}"


def find(folder: str = "work") -> str:
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise ApiError(f"Папка не найдена: {root}")
    lines = [f"{root}:"]
    for path in document.find_transcripts(root):
        try:
            doc = open_document(path)
        except (DocumentError, OSError):
            continue
        roles = ", ".join(dict.fromkeys(e.speaker for e in doc.entries if e.speaker))
        parts = [
            str(path.relative_to(root)),
            f"{len(doc.entries)} реплик",
            _minutes(doc.end_of(len(doc.entries) - 1)),
            roles or "без ролей",
        ]
        if doc.data:
            parts.append("есть данные моделей")
        if document.find_audio(doc) is None:
            parts.append("запись не найдена")
        lines.append("  " + " · ".join(parts))
    return "\n".join(lines) if len(lines) > 1 else f"В папке {root} расшифровок нет."


def _lost(doc: Document, min_words: int = 3) -> list[tuple[int, Any]]:
    """Потерянные фразы и номер реплики, после которой они звучат."""
    if not doc.data:
        return []
    from a2t_lib.hypotheses import Stream

    words = [
        word
        for i, entry in enumerate(doc.entries)
        for word in spread_words(entry.text, entry.start, doc.end_of(i))
    ]
    sources = {"итог распознавания": final_stream(doc.data), **doc.streams}
    out = []
    for phrase in lost_phrases(Stream(words), sources, min_words=min_words):
        before = sum(1 for entry in doc.entries if entry.start <= phrase.start)
        out.append((before, phrase))
    return out


def overview(path: str) -> str:
    doc = open_document(path)
    audio = document.find_audio(doc)
    lines = [_header(doc), f"Файл: {doc.path}", f"Запись: {audio or 'не найдена'}"]
    totals: dict[str, list[float]] = {}
    for i, entry in enumerate(doc.entries):
        spoken = totals.setdefault(entry.speaker or "без роли", [0, 0, 0.0])
        spoken[0] += 1
        spoken[1] += len(entry.text.split())
        spoken[2] += max(0.0, doc.end_of(i) - entry.start)
    for name, (count, words, seconds) in totals.items():
        lines.append(f"  {name}: реплик {count:.0f}, слов {words:.0f}, {_minutes(seconds)}")
    marks = sum(entry.text.count("[") for entry in doc.entries)
    lines.append(f"Пометок в квадратных скобках: {marks}")
    if doc.transcript.flagged:
        numbers = [index + 1 for index in sorted(doc.transcript.flagged)]
        lines.append(f"Модели не сошлись при распознавании (знак ?): {_ranges(numbers)}")
    if doc.data is None:
        lines.append(
            "Данных моделей нет (*.data.json): расхождения и потери не видны. "
            "opinion добавит второе мнение без нового прогона."
        )
        return "\n".join(lines)
    disputed = [
        index + 1
        for index in range(len(doc.entries))
        if any(v.backing >= 2 for v in document.variants_of(doc, index))
    ]
    lines.append(f"Модели: {document.legend(doc) or 'нет'}")
    if doc.data.diarizer:
        lines.append(f"Голоса разделил: {ENGINES.get(doc.data.diarizer, doc.data.diarizer)}")
    lines.append(
        f"Две и больше моделей услышали не то, что в тексте: {_ranges(disputed) or 'нет'}"
        + (" (read only=disputed)" if disputed else "")
    )
    lost = _lost(doc)
    lines.append(
        f"Фраз, которых нет в тексте, хотя модели их слышали: {len(lost)}"
        + (" (lost)" if lost else "")
    )
    return "\n".join(lines)


def _ranges(numbers: Sequence[int]) -> str:
    """1, 2, 3, 7 → «1–3, 7»."""
    out: list[list[int]] = []
    for number in numbers:
        if out and number == out[-1][1] + 1:
            out[-1][1] = number
        else:
            out.append([number, number])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in out)


def _selection(doc: Document, first: int, last: int, start: str, end: str) -> list[int]:
    total = len(doc.entries)
    if first and not 1 <= first <= total:
        raise ApiError(f"Реплики {first} нет: в расшифровке 1–{total}.")
    since = parse_time(start) if start else 0.0
    until = parse_time(end) if end else float("inf")
    low, high = (first or 1) - 1, min(last or total, total)
    return [i for i in range(low, high) if doc.end_of(i) > since and doc.entries[i].start <= until]


def read(
    path: str,
    first: int = 0,
    last: int = 0,
    start: str = "",
    end: str = "",
    only: str = "all",
    variants: bool = False,
    min_models: int = 2,
    minor: bool = False,
    max_chars: int = 20_000,
) -> str:
    doc = open_document(path)
    if (variants or only == "disputed") and not doc.streams:
        raise ApiError(
            "Рядом нет данных моделей (*.data.json), расхождений не видно. "
            "opinion добавит второе мнение."
        )
    shown = document.view(
        doc,
        _selection(doc, first, last, start, end),
        variants=variants,
        only=only,
        min_models=min_models,
        minor=minor,
        max_chars=max(1_000, max_chars),
    )
    lines = [_header(doc)]
    if variants or only == "disputed":
        lines.append(f"{{в тексте|модель: что услышала}} · {document.legend(doc)}")
    lines += shown.lines or ["Таких реплик нет."]
    if shown.next:
        lines.append(f"… дальше: first={shown.next}")
    return "\n".join(lines)


def search(
    query: str, path: str = "work", regex: bool = False, speaker: str = "", limit: int = 50
) -> str:
    def plain(text: str) -> str:
        return text.casefold().replace("ё", "е")

    try:
        pattern = re.compile(plain(query) if regex else re.escape(plain(query.strip())))
    except re.error as exc:
        raise ApiError(f"Ошибка в регулярном выражении: {exc}") from None
    if not query.strip():
        raise ApiError("Пустой запрос.")
    place = Path(path).expanduser().resolve()
    paths = document.find_transcripts(place) if place.is_dir() else [place]
    lines: list[str] = []
    count = 0
    for file in paths:
        try:
            doc = open_document(file)
        except DocumentError:
            if place.is_dir():
                continue
            raise
        name = str(doc.path.relative_to(place)) if place.is_dir() else doc.path.name
        hits = [
            i
            for i, entry in enumerate(doc.entries)
            if pattern.search(plain(entry.text)) and (not speaker or entry.speaker == speaker)
        ]
        count += len(hits)
        if hits and len(lines) < limit:
            lines.append(f"{name} · ревизия {doc.revision}:")
            for i in hits[: max(0, limit - len(lines))]:
                lines.append("  " + document.format_entry(doc, i))
    if not count:
        return f"«{query}» не найдено, расшифровок просмотрено: {len(paths)}."
    return "\n".join([f"Найдено реплик: {count}", *lines])


def lost(path: str, min_words: int = 3) -> str:
    doc = open_document(path)
    if doc.data is None:
        raise ApiError("Рядом нет данных моделей (*.data.json): сравнивать не с чем.")
    found = _lost(doc, max(2, min_words))
    if not found:
        return f"{_header(doc)}\nПотерянных фраз нет."
    lines = [_header(doc), "Модели слышали, в тексте рядом нет:"]
    for before, phrase in found:
        names = ", ".join(model_title(name) for name in phrase.models)
        lines.append(
            f"  {format_clock(phrase.start)}–{format_clock(phrase.end)}, после реплики {before}: "
            f"«{phrase.text}» ({names})"
        )
    return "\n".join(lines)


# ── Прослушивание ────────────────────────────────────────────────────────────


_MODE_MARKS = {"plain": "", "loud": "+", "slow": "~"}


def _spans(doc: Document | None, places: Sequence[str]) -> list[tuple[str, float, float]]:
    out = []
    for place in places:
        text = str(place).strip().replace("–", "-")
        if ":" in text or "." in text:
            begin, dash, finish = text.partition("-")
            if not dash:
                raise ApiError(f"{place!r}: нужен промежуток, например 00:12:30-00:12:41")
            start, end = parse_time(begin), parse_time(finish)
            label = f"{format_clock(start)}–{format_clock(end)}"
        else:
            if doc is None:
                raise ApiError("Номера реплик есть только у расшифровки; для записи нужно время.")
            numbers = parse_numbers(text, len(doc.entries))
            # Время в расшифровке округлено до секунды вниз.
            start = max(0.0, doc.entries[numbers[0]].start - 0.4)
            end = doc.end_of(numbers[-1]) + 1.0
            label = "\n".join(document.format_entry(doc, i) for i in numbers)
        if end - start <= 0:
            raise ApiError(f"{place!r}: конец раньше начала")
        if end - start > 300:
            raise ApiError(f"{place!r}: не больше 5 минут за раз")
        out.append((label, start, end))
    return out


def listen(
    path: str = "",
    at: Sequence[str] = (),
    models: Sequence[str] = (),
    slow: bool = False,
    prompt: str = "",
    words: bool = False,
    language: str = "ru",
    device: str = "auto",
    audio: str = "",
    release: bool = False,
) -> str:
    from a2t_lib import listener

    if release:
        freed = listener.stop()
        return "Видеопамять освобождена." if freed else "Модели и так не были загружены."
    if not path:
        raise ApiError("listen: укажите path — расшифровку или запись.")
    target = Path(path).expanduser().resolve()
    doc = None
    if target.suffix.lower() in AUDIO_EXTENSIONS:
        sound = _file(path)
        try:
            doc = open_document(target)
        except DocumentError:
            doc = None
    else:
        doc = open_document(path)
        found = document.find_audio(doc, audio or None)
        if found is None:
            raise ApiError(f"Запись для {doc.path.name} не найдена, укажите audio.")
        sound = found
    if not at:
        raise ApiError("Укажите at: номера реплик («41», «41-43») или время («00:12:30-00:12:41»).")
    places = _spans(doc, at)
    try:
        results = listener.listen(
            sound,
            [(start, end) for _, start, end in places],
            models=models or None,
            slow=slow,
            prompt=prompt,
            device=device,
            language=language.strip().lower() or "ru",
        )
    except listener.ListenError as exc:
        raise ApiError(str(exc)) from None
    names = list(dict.fromkeys(h["model"] for item in results for h in item["heard"]))
    tags = short_tags(names)
    marks = "+ тихое громче" + (", ~ медленнее" if slow else "")
    legend = ", ".join(f"{tag} = {model_title(name)}" for name, tag in tags.items())
    lines = [f"{sound.name} · {legend}; {marks}"]
    for (label, _, _), item in zip(places, results, strict=True):
        lines += ["", label]
        same: dict[str, list[str]] = {}
        shown: dict[str, str] = {}
        for heard in item["heard"]:
            key = re.sub(r"[^а-яa-z0-9]+", " ", heard["text"].casefold().replace("ё", "е")).strip()
            same.setdefault(key, []).append(tags[heard["model"]] + _MODE_MARKS[heard["mode"]])
            shown.setdefault(key, heard["text"])
        lines += [f"  {' '.join(who)}: {shown[key]}" for key, who in same.items()]
        if words and item["words"]:
            timed = " ".join(f"{text}@{_stamp(begin)}" for text, begin, _ in item["words"])
            lines.append(f"  слова: {timed}")
    return "\n".join(lines)


def _stamp(seconds: float) -> str:
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:04.1f}"


# ── Правка ───────────────────────────────────────────────────────────────────


def edit(path: str, revision: str, edits: Sequence[Any], dry_run: bool = False) -> str:
    doc, result, unheard = document.edit_document(path, edits, revision=revision, dry_run=dry_run)
    head = (
        f"Проверка без записи, ревизия прежняя: {revision}."
        if dry_run
        else f"Сохранено. Новая ревизия {doc.revision}, реплик {len(doc.entries)}."
    )
    if result.renumbered:
        head += " Номера реплик сдвинулись."
    if result.deleted:
        head += f" Удалено реплик: {result.deleted}."
    lines = [head]
    shown = result.changed[:60]
    lines += [document.format_entry(doc, index) for index in shown]
    if len(result.changed) > len(shown):
        lines.append(f"… и ещё {len(result.changed) - len(shown)}")
    for index, tokens in list(unheard.items())[:30]:
        lines.append(
            f"Проверьте реплику {index + 1}: этих слов не слышала ни одна модель — "
            + ", ".join(f"«{token}»" for token in tokens)
        )
    return "\n".join(lines)


def undo(path: str) -> str:
    txt = document.resolve_transcript(path)
    document.undo(txt)
    return f"Возвращена предыдущая версия. {_header(open_document(txt))}"


def speakers_params(
    doc: Document,
    audio: Path,
    *,
    speakers: Any,
    names: Sequence[str],
    diarizer: str,
    dictionary: str,
    corrections: str,
    wait_gpu: bool,
) -> dict[str, Any]:
    """Проверенные параметры задания speakers: общие для команд и окна."""
    return {
        "transcript": str(doc.path),
        "audio": str(audio),
        "num_speakers": _speakers_count(speakers),
        "speaker_names": clean_names(names),
        "diarizer": _diarizer(diarizer),
        "dictionary": _dictionary(dictionary),
        "corrections": str(_file(corrections)) if corrections else "",
        "wait_gpu": wait_gpu,
    }


def speakers(
    path: str,
    speakers: str = "auto",
    names: Sequence[str] = (),
    diarizer: str = "auto",
    audio: str = "",
    dictionary: str = "",
    corrections: str = "",
    wait_gpu: bool = True,
) -> str:
    doc = open_document(path)
    if doc.data is None or not doc.data.chunks:
        raise ApiError(
            "Рядом нет данных распознавания (*.data.json), голоса заново не разделить: "
            "нужен новый прогон transcribe."
        )
    sound = document.find_audio(doc, audio or None)
    if sound is None:
        raise ApiError("Запись не найдена, укажите audio.")
    params = speakers_params(
        doc,
        sound,
        speakers=speakers,
        names=names,
        diarizer=diarizer,
        dictionary=dictionary,
        corrections=corrections,
        wait_gpu=wait_gpu,
    )
    job = jobs.start("speakers", params, title=doc.files.stem)
    return _started(
        job, "Текст соберётся заново из распознавания: ручные правки останутся в .history."
    )


def opinion(
    path: str,
    model: str = "large-v3",
    audio: str = "",
    prompt: str = "",
    language: str = "ru",
    wait_gpu: bool = True,
) -> str:
    doc = open_document(path)
    sound = document.find_audio(doc, audio or None)
    if sound is None:
        raise ApiError("Запись не найдена, укажите audio.")
    info = find_model(model)
    if info is None or info.source not in ("gigaam", "whisper"):
        names = [m.id for m in MODELS if m.source in ("gigaam", "whisper")]
        raise ApiError(f"Модель {model!r} не подходит. Есть: {', '.join(names)}")
    if problem := package_problem(info):
        raise ApiError(f"{info.title}: {problem}")
    job = jobs.start(
        "opinion",
        {
            "transcript": str(doc.path),
            "audio": str(sound),
            "model": model,
            "prompt": prompt,
            "language": language,
            "wait_gpu": wait_gpu,
        },
        title=f"{doc.files.stem}, {info.title}",
    )
    return _started(job, "Текст не изменится: слова модели появятся в расхождениях (read).")


# ── Результаты ───────────────────────────────────────────────────────────────

EXPORT_FORMATS = ("docx", "srt", "txt", "json")


def export(
    path: str, format: str = "docx", out: str = "", timestamps: bool = True, overwrite: bool = False
) -> str:
    from a2t_lib.engine import _write_text
    from a2t_lib.export_docx import save_docx
    from a2t_lib.transcript_io import render

    doc = open_document(path)
    stem = doc.files.stem
    target = Path(out).expanduser().resolve() if out else doc.path.with_name(f"{stem}.{format}")
    if target.is_dir():
        target = target / f"{stem}.{format}"
    if target == doc.path:
        raise ApiError("Это сама расшифровка: укажите другой out.")
    if target.exists() and not overwrite:
        raise ApiError(f"Файл уже есть: {target}. Заменить: overwrite=true")
    if format == "docx":
        recorded = document.find_audio(doc)
        stamp = (recorded or doc.path).stat().st_mtime
        save_docx(
            doc.path,
            target,
            audio_name=f"{stem}.m4a",
            when=datetime.fromtimestamp(stamp).date() if stamp else date.today(),
            timestamps=timestamps,
        )
    elif format == "json":
        rows = [
            {
                "n": i + 1,
                "start": entry.start,
                "end": round(doc.end_of(i), 3),
                "speaker": entry.speaker,
                "text": entry.text,
            }
            for i, entry in enumerate(doc.entries)
        ]
        _write_text(target, json.dumps(rows, ensure_ascii=False, indent=1))
    else:
        rendered = render(doc.transcript)
        key = "srt" if format == "srt" else ("txt" if timestamps else "plain")
        _write_text(target, rendered[key])
    return f"Готово: {target}"


def check_report(path: str, report: str, speakers: Sequence[str] = ()) -> str:
    from a2t_lib.report_check import check_report as check
    from a2t_lib.report_check import read_report

    doc = open_document(path)
    found = check(doc.entries, read_report(_file(report)), speakers)
    lines = [f"{Path(report).name} ↔ {_header(doc)}"]
    if found.missing:
        lines.append(f"Почти не отражено в документе, реплик {len(found.missing)}:")
        lines += [
            f"  {document.format_entry(doc, m.index)} ({m.coverage:.0%} слов)"
            for m in found.missing
        ]
    if found.quotes:
        lines.append("Цитаты, которых в записи нет или они звучат иначе:")
        for quote in found.quotes:
            absent = ", ".join(quote.absent)
            lines.append(f"  «{quote.text}» — нет слов: {absent}")
            lines.append(f"    похоже на: {document.format_entry(doc, quote.index)}")
    if found.numbers:
        lines.append(f"Числа, которых нет в записи: {', '.join(found.numbers)}")
    if found.names:
        lines.append(f"Имена и названия, которых нет в записи: {', '.join(found.names)}")
    if len(lines) == 1:
        lines.append("Расхождений не найдено.")
    return "\n".join(lines)


# ── Список команд ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Param:
    name: str
    help: str
    kind: str = "string"  # string | integer | number | boolean | list | edits
    default: Any = ""
    required: bool = False
    choices: tuple[str, ...] = ()

    def schema(self) -> dict[str, Any]:
        out: dict[str, Any] = {"description": self.help}
        if self.kind == "list":
            out |= {"type": "array", "items": {"type": "string"}}
        elif self.kind == "edits":
            out |= {"type": "array", "items": EDIT_SCHEMA}
        else:
            out["type"] = self.kind
        if self.choices:
            out["enum"] = list(self.choices)
        if not self.required and self.default not in ("", (), None):
            out["default"] = self.default
        return out


@dataclass(frozen=True)
class Command:
    name: str
    title: str
    help: str
    run: Callable[..., str]
    params: tuple[Param, ...] = ()
    read_only: bool = True
    destructive: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {param.name: param.schema() for param in self.params},
            "required": [param.name for param in self.params if param.required],
            "additionalProperties": False,
        }

    def call(self, arguments: dict[str, Any]) -> str:
        """Проверяет аргументы и выполняет команду."""
        known = {param.name: param for param in self.params}
        unknown = [name for name in arguments if name not in known]
        if unknown:
            raise ApiError(
                f"{self.name}: нет параметров {', '.join(unknown)}. Есть: {', '.join(known)}"
            )
        values = {}
        for name, param in known.items():
            if arguments.get(name) is None:
                if param.required:
                    raise ApiError(f"{self.name}: не хватает параметра {name}")
                continue
            values[name] = _convert(self.name, param, arguments[name])
        return self.run(**values)


def _convert(command: str, param: Param, value: Any) -> Any:
    """Клиент MCP может прислать число строкой, а список — одной строкой: принимаем и так."""
    try:
        if param.kind == "integer":
            value = int(value)
        elif param.kind == "number":
            value = float(value)
        elif param.kind == "boolean" and not isinstance(value, bool):
            value = {"true": True, "false": False}[str(value).strip().lower()]
        elif param.kind == "list":
            value = [str(v) for v in value] if isinstance(value, list | tuple) else [str(value)]
        elif param.kind == "edits":
            value = json.loads(value) if isinstance(value, str) else value
            value = value if isinstance(value, list) else [value]
        elif param.kind == "string":
            value = str(value)
    except (KeyError, TypeError, ValueError):
        raise ApiError(f"{command}: параметр {param.name} — не {param.kind}: {value!r}") from None
    if param.choices and value not in param.choices:
        raise ApiError(f"{command}: {param.name} — одно из: {', '.join(param.choices)}")
    return value


EDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": list(document.OPERATIONS)},
        "n": {"type": ["integer", "string"], "description": "Номер реплики или «12-15»"},
        "text": {"type": "string"},
        "find": {"type": "string"},
        "replace": {"type": "string"},
        "all": {"type": "boolean"},
        "speaker": {"type": "string"},
        "to": {"type": "string"},
        "at": {"type": "string"},
        "after": {"type": "integer"},
        "time": {"type": "string"},
        "since": {"type": "string"},
        "until": {"type": "string"},
    },
    "required": ["op"],
}

EDIT_HELP = (
    "Правит расшифровку списком операций: применяются все или ни одна, прежняя версия "
    "сохраняется (undo). Номера реплик — из read с той же ревизией, внутри списка они не "
    "сдвигаются. Операции:\n"
    "text {n, text} — новый текст реплики;\n"
    "replace {n, find, replace, all?} — замена внутри реплики, find должен встретиться один раз;\n"
    "speaker {n, speaker} — чья реплика (n можно «12-15»);\n"
    "split {n, at, speaker?, time?} — разрезать перед словами at, вторую часть отдать speaker;\n"
    "merge {n: «12-13»} — склеить подряд идущие; delete {n} — удалить;\n"
    "insert {after, time, text, speaker} — вставить после реплики after (0 — в начало);\n"
    "rename {speaker, to, since?, until?} — переименовать говорящего.\n"
    "Не расслышанное помечайте [неразборчиво]. Не дописывайте того, чего не слышала ни одна модель."
)

_PATH = Param(
    "path", "Расшифровка .txt, её аудиозапись или папка с одной расшифровкой", required=True
)
_WAIT_GPU = Param(
    "wait_gpu", "Ждать, пока видеокарту освободит другая программа, например игра", "boolean", True
)
_AUDIO = Param("audio", "Путь к записи, если она лежит не рядом с расшифровкой")
_DIARIZER = Param(
    "diarizer",
    "Чем делить голоса: auto — nemotron, он точнее; pyannote — запасной вариант",
    default="auto",
    choices=("auto", *ENGINES),
)
_SPEAKERS = Param(
    "speakers",
    "Сколько человек говорит: число или auto. Если число известно, передайте его: "
    "похожие голоса так разделяются надёжнее",
    default="auto",
)
_NAMES = Param("names", "Имена или роли в порядке первого появления в записи", "list", ())

COMMANDS: tuple[Command, ...] = (
    Command(
        "status",
        "Состояние",
        "Что установлено, свободна ли видеокарта, какие есть наборы моделей и идущие задания. "
        "Начинайте с этой команды.",
        status,
    ),
    Command(
        "models",
        "Модели",
        "Список моделей: зачем нужна, размер, скачана ли. С download — скачать в фоне.",
        models,
        (Param("download", "Идентификаторы моделей для загрузки", "list", ()),),
        read_only=False,
    ),
    Command(
        "transcribe",
        "Расшифровать записи",
        "Запускает расшифровку в фоне и сразу возвращает номер задания. По умолчанию — русский "
        "режим с набором моделей из окна программы, речь делится по голосам. Готовую "
        "расшифровку без overwrite не трогает.",
        transcribe,
        (
            Param("audio", "Аудио- и видеофайлы или папка с ними", "list", (), required=True),
            Param(
                "profile",
                "Набор моделей: " + "; ".join(f"{p.id} — {p.title}" for p in PROFILES),
                choices=("", *(p.id for p in PROFILES)),
            ),
            _SPEAKERS,
            _NAMES,
            Param("diarize", "Делить речь по голосам", "boolean", True),
            _DIARIZER,
            Param("output_dir", "Куда сохранить (по умолчанию рядом с записью)"),
            Param("dictionary", "JSON-словарь замен (по умолчанию выбранный в программе)"),
            Param("corrections", "JSON ручных исправлений, привязанных ко времени"),
            Param(
                "llm_check",
                "Языковая модель выберет вариант в спорных местах (+9 ГБ при первой загрузке)",
                "boolean",
                False,
            ),
            Param("primary", "Своя основная модель GigaAM или путь к .ckpt вместо набора"),
            Param("verify", "Своя проверочная модель вместо набора"),
            Param("voters", "Одна или две свои голосующие модели вместо набора", "array"),
            Param(
                "mode",
                "russian — GigaAM, только русский; whisper — любые языки",
                default="russian",
                choices=("russian", "whisper"),
            ),
            Param("language", "Язык для whisper: ru, en, … или auto", default="ru"),
            Param(
                "preset",
                "Режим whisper",
                default="safe",
                choices=("safe", "balanced", "max_quality", "fast"),
            ),
            Param("prompt", "Подсказка для whisper: тема, имена"),
            Param("hotwords", "Редкие слова для whisper через пробел"),
            _WAIT_GPU,
            Param("overwrite", "Заменить готовую расшифровку", "boolean", False),
        ),
        read_only=False,
    ),
    Command(
        "jobs",
        "Фоновые задания",
        "Без id — список заданий. С id — ход работы, журнал и пути к результатам.",
        show_jobs,
        (
            Param("id", "Номер задания"),
            Param(
                "wait",
                f"Сколько секунд ждать окончания (до {MAX_WAIT_S}), прежде чем ответить",
                "integer",
                0,
            ),
            Param("cancel", "Остановить; сделанное сохранится", "boolean", False),
            Param("resume", "Продолжить прерванное с того же места", "boolean", False),
        ),
        read_only=False,
    ),
    Command(
        "find",
        "Найти расшифровки",
        "Расшифровки в папке: длина, роли, есть ли запись и данные моделей.",
        find,
        (Param("folder", "Папка, вложенные просматриваются тоже", default="work"),),
    ),
    Command(
        "overview",
        "Обзор расшифровки",
        "Кто сколько говорит, где модели разошлись, сколько фраз потеряно, найдена ли запись. "
        "Удобно перед вычиткой.",
        overview,
        (_PATH,),
    ),
    Command(
        "read",
        "Читать расшифровку",
        "Реплики с номерами: «12 00:01:05 Клиент: текст»; знак ? — модели не сошлись. "
        "Возвращает ревизию, она нужна для edit. Длинный текст отдаёт частями.",
        read,
        (
            _PATH,
            Param("first", "С какой реплики", "integer", 0),
            Param("last", "По какую реплику", "integer", 0),
            Param("start", "С какого времени, например 00:12:00"),
            Param("end", "По какое время"),
            Param(
                "only",
                "all — все; disputed — где другие модели услышали иное; flagged — со знаком ?",
                default="all",
                choices=("all", "disputed", "flagged"),
            ),
            Param(
                "variants",
                "Показать расхождения прямо в тексте: {дома|C3 M2: там}",
                "boolean",
                False,
            ),
            Param(
                "min_models",
                "Для disputed: сколько моделей должны сойтись на другом варианте",
                "integer",
                2,
            ),
            Param("minor", "Показывать и мелочи: «ну», «вот», «угу»", "boolean", False),
            Param("max_chars", "Сколько знаков вернуть за раз", "integer", 20_000),
        ),
    ),
    Command(
        "search",
        "Поиск",
        "Ищет слова в расшифровке или во всех расшифровках папки, регистр и «ё» не важны.",
        search,
        (
            Param("query", "Что искать", required=True),
            Param("path", "Расшифровка или папка", default="work"),
            Param("regex", "Запрос — регулярное выражение", "boolean", False),
            Param("speaker", "Только реплики этого говорящего"),
            Param("limit", "Сколько строк показать", "integer", 50),
        ),
    ),
    Command(
        "lost",
        "Потерянные фразы",
        "Фразы, которые модели слышали, но которых нет рядом в тексте. Проверяйте после правок.",
        lost,
        (_PATH, Param("min_words", "Сколько слов подряд считать фразой", "integer", 3)),
    ),
    Command(
        "listen",
        "Переслушать место",
        "Несколько моделей заново слушают отрезки записи: как есть, с подтянутой тихой речью и, "
        "по желанию, замедленно. Первый вызов грузит модели (до минуты), следующие быстрые; "
        "через 10 минут без вызовов видеопамять освобождается.",
        listen,
        (
            replace(_PATH, required=False),
            Param(
                "at",
                "Места: номера реплик («41», «41-43») или время («00:12:30-00:12:41»)",
                "list",
                (),
            ),
            Param(
                "models",
                "Чем слушать (по умолчанию скачанные из: v3_e2e_rnnt, v3_e2e_ctc, "
                "multilingual_v2_rnnt, large-v3)",
                "list",
                (),
            ),
            Param("slow", "Ещё и замедленно, с подавлением шума", "boolean", False),
            Param("prompt", "Подсказка для Whisper: имена и слова, которые могут звучать"),
            Param("words", "Показать время каждого слова", "boolean", False),
            Param(
                "language",
                "Язык записи: ru, en, … или auto. Записи не на русском слушает только Whisper",
                default="ru",
            ),
            Param(
                "device",
                "cpu — слушать на процессоре, если видеокарта занята",
                default="auto",
                choices=("auto", "cpu"),
            ),
            _AUDIO,
            Param("release", "Выгрузить модели и освободить видеопамять", "boolean", False),
        ),
    ),
    Command(
        "edit",
        "Править расшифровку",
        EDIT_HELP,
        edit,
        (
            _PATH,
            Param("revision", "Ревизия из read", required=True),
            Param("edits", "Список операций", "edits", (), required=True),
            Param("dry_run", "Только проверить, ничего не записывая", "boolean", False),
        ),
        read_only=False,
        destructive=True,
    ),
    Command(
        "undo",
        "Отменить правку",
        "Возвращает расшифровку к версии до последней правки или прогона. Можно повторять.",
        undo,
        (_PATH,),
        read_only=False,
        destructive=True,
    ),
    Command(
        "speakers",
        "Заново разделить голоса",
        "Делит готовый текст по голосам ещё раз, без повторного распознавания: с другим числом "
        "говорящих или другой моделью. Ручные правки при этом сбрасываются (undo их вернёт).",
        speakers,
        (
            _PATH,
            _SPEAKERS,
            _NAMES,
            _DIARIZER,
            _AUDIO,
            Param("dictionary", "JSON-словарь замен"),
            Param("corrections", "JSON ручных исправлений"),
            _WAIT_GPU,
        ),
        read_only=False,
        destructive=True,
    ),
    Command(
        "opinion",
        "Второе мнение",
        "Прогоняет всю запись ещё одной моделью. Текст не меняется: её слова появятся в "
        "расхождениях (read variants=true). Работает и для старых расшифровок.",
        opinion,
        (
            _PATH,
            Param("model", "Модель, например large-v3 или v4_rnnt", default="large-v3"),
            _AUDIO,
            Param("prompt", "Подсказка для Whisper"),
            Param("language", "Язык для Whisper: ru, en, … или auto", default="ru"),
            _WAIT_GPU,
        ),
        read_only=False,
    ),
    Command(
        "export",
        "Сохранить в Word и других форматах",
        "Word (время и роль жирным, пометки жёлтым), субтитры, текст или JSON.",
        export,
        (
            _PATH,
            Param("format", "Формат файла", default="docx", choices=EXPORT_FORMATS),
            Param("out", "Файл или папка (по умолчанию рядом с расшифровкой)"),
            Param("timestamps", "Со временем реплик", "boolean", True),
            Param("overwrite", "Заменить существующий файл", "boolean", False),
        ),
        read_only=False,
    ),
    Command(
        "check_report",
        "Сверить документ с записью",
        "Сверяет отчёт или заключение (.docx, .txt, .md) с расшифровкой: какие слова собеседника "
        "не попали в документ, каких цитат, чисел и имён в записи не было.",
        check_report,
        (
            _PATH,
            Param("report", "Путь к документу", required=True),
            Param(
                "speakers",
                "Чьи реплики должны быть отражены (по умолчанию все, кроме ведущего беседу)",
                "list",
                (),
            ),
        ),
    ),
)

_BY_NAME = {command.name: command for command in COMMANDS}

INSTRUCTIONS = """audio2text — локальная расшифровка речи. Записи и тексты конфиденциальны: \
всё считается на этом компьютере, никуда их не отправляйте.

Обычный порядок:
1. status — свободна ли видеокарта, что установлено.
2. transcribe — запуск в фоне. Если известно, сколько человек говорит, передайте speakers и names.
3. jobs id=… wait=600 — дождаться окончания.
4. overview, затем read — прочитать текст целиком. Роли проверяйте по смыслу: кто спрашивает, \
кто отвечает.
5. Сомнительные места: read only=disputed, lost, listen (slow=true для невнятных).
6. edit — исправления пачками. Не расслышали — [неразборчиво], не додумывайте.
7. lost — не пропало ли что-то при правке; export — Word.
Если пользователь играет, задания сами подождут видеокарту; listen можно вызвать с device=cpu."""


def find_command(name: str) -> Command:
    command = _BY_NAME.get(name)
    if command is None:
        raise ApiError(f"Нет команды {name!r}. Есть: {', '.join(_BY_NAME)}")
    return command


# Ошибки, текст которых понятен без трассировки.
EXPECTED_ERRORS = (ApiError, DocumentError, JobError, FileNotFoundError, RuntimeError, ValueError)
