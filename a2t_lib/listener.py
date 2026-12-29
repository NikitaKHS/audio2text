"""Повторное прослушивание отрезка записи несколькими моделями.

Модели грузятся десятки секунд, поэтому их держит отдельный процесс: первый запрос его
запускает, следующие отвечают за секунды. После десяти минут без запросов процесс
завершается и освобождает видеопамять целиком. Общение — через локальный канал с ключом,
наружу ничего не уходит.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from a2t_lib.models import ensure_model, find_model, is_downloaded, model_title, package_problem
from a2t_lib.workspace import FileLock, gpu_lock, home, read_json, spawn_detached, write_json

SAMPLE_RATE = 16_000
IDLE_S = 600.0
START_TIMEOUT_S = 90.0
REPLY_TIMEOUT_S = 900.0
# Длиннее модели не слушают: отрезок режется на окна с нахлёстом.
WINDOW_MAX_S = 22.0
WINDOW_S = 14.0
WINDOW_OVERLAP_S = 1.5
# Хвост короче этого присоединяется к последнему окну: на обрывках модели ошибаются чаще.
WINDOW_TAIL_S = 5.0
SLOW_FACTOR = 0.82
# Чем слушать, если модели не названы: берутся те из списка, что уже скачаны.
DEFAULT_MODELS = ("v3_e2e_rnnt", "v3_e2e_ctc", "multilingual_v2_rnnt", "large-v3")
CPU_MODELS = ("v3_e2e_rnnt", "v3_e2e_ctc")
# Записи на других языках GigaAM слышит как русскую речь: их слушает только Whisper.
WHISPER_MODELS = ("large-v3", "large-v3-turbo")
RUSSIAN = "ru"
AUDIO_CACHE = 2

PLAIN = "plain"
LOUD = "loud"
SLOW = "slow"


class ListenError(RuntimeError):
    """Ошибка, которую стоит показать как есть."""


# ── Звук ─────────────────────────────────────────────────────────────────────


def windows(start: float, end: float) -> list[tuple[float, float]]:
    """Отрезок целиком или окна по 14 с с нахлёстом, чтобы не разрезать слово."""
    if end - start <= WINDOW_MAX_S:
        return [(start, end)]
    out: list[tuple[float, float]] = []
    position = start
    while position + WINDOW_S + WINDOW_TAIL_S < end:
        out.append((position, position + WINDOW_S))
        position += WINDOW_S - WINDOW_OVERLAP_S
    return [*out, (position, end)]


def slow_down(samples: Any, factor: float = SLOW_FACTOR) -> Any:
    """Замедленная копия без гула и шипения, с выровненной громкостью (фильтры FFmpeg)."""
    import av
    import numpy as np
    from av.filter import Graph

    graph = Graph()
    last = graph.add_abuffer(sample_rate=SAMPLE_RATE, format="flt", layout="mono")
    for name, arguments in (
        ("highpass", "f=110"),
        ("afftdn", "nr=10:nf=-40"),
        ("dynaudnorm", "f=250:g=11:m=12"),
        ("atempo", f"{factor}"),
        ("aresample", f"{SAMPLE_RATE}"),
        ("aformat", "sample_fmts=flt:channel_layouts=mono"),
    ):
        step = graph.add(name, arguments)
        last.link_to(step)
        last = step
    sink = graph.add("abuffersink")
    last.link_to(sink)
    graph.configure()
    frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(samples, dtype=np.float32)[None], format="flt", layout="mono"
    )
    frame.sample_rate = SAMPLE_RATE
    graph.push(frame)
    graph.push(None)
    parts = []
    while True:
        try:
            parts.append(graph.pull().to_ndarray().reshape(-1))
        except (av.error.BlockingIOError, av.error.EOFError):
            break
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)


def echoes_prompt(text: str, prompt: str) -> bool:
    """Whisper в тишине повторяет подсказку вместо речи: такой ответ нужно переспросить."""

    def squeeze(value: str) -> str:
        return re.sub(r"[^a-zа-я0-9]+", "", value.casefold().replace("ё", "е"))

    heard = squeeze(text)
    return len(heard) <= 8 or heard[-25:] in squeeze(prompt)


# ── Модели ───────────────────────────────────────────────────────────────────


def pick_models(names: Sequence[str] | None, device: str, language: str = RUSSIAN) -> list[str]:
    """Проверяет названные модели или выбирает из скачанных."""
    if names:
        out = []
        for name in names:
            info = find_model(name)
            if info is None or info.source not in ("gigaam", "whisper"):
                raise ListenError(
                    f"Модель {name!r} для прослушивания не подходит. "
                    f"Есть: {', '.join(DEFAULT_MODELS)}, v4_rnnt, v4_ctc, large-v3-turbo."
                )
            out.append(name)
        return list(dict.fromkeys(out))
    russian = language == RUSSIAN
    choice = (CPU_MODELS if device == "cpu" else DEFAULT_MODELS) if russian else WHISPER_MODELS
    ready = [
        name for name in choice if is_downloaded(name) and not package_problem(find_model(name))
    ]
    if not ready:
        raise ListenError(
            f"Ни одна модель для прослушивания не скачана. Скачайте: models --download {choice[0]}"
        )
    return ready if russian else ready[:1]


class Ears:
    """Загруженные модели и последние записи; живёт в отдельном процессе."""

    def __init__(self) -> None:
        self._models: dict[tuple[str, str], Any] = {}
        self._audio: dict[tuple[str, int, int], tuple[Any, Any]] = {}

    def loaded(self) -> list[str]:
        return [name for name, _ in self._models]

    def audio(self, path: Path) -> tuple[Any, Any]:
        """Запись целиком: как есть и с подтянутой тихой речью."""
        from faster_whisper.audio import decode_audio

        from a2t_lib.accuracy import level_audio

        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._audio:
            samples = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
            while len(self._audio) >= AUDIO_CACHE:
                self._audio.pop(next(iter(self._audio)))
            self._audio[key] = (samples, level_audio(samples))
        return self._audio[key]

    def prepare(self, names: Sequence[str], device: str) -> None:
        """Грузит недостающие модели, если видеокарта не занята игрой."""
        from a2t_lib.hardware import gpu_busy_reason, gpu_load, memory_needed_mb

        needed = [name for name in names if (name, device) not in self._models]
        if not needed:
            return
        for name in needed:
            ensure_model(name)
        if device != "cpu":
            need = memory_needed_mb(find_model(name).size_mb for name in needed)
            load = gpu_load()
            if load is not None and gpu_lock().held_by_someone():
                # Загружена своей же расшифровкой: важна только память.
                load = type(load)(0, load.memory_free_mb, load.memory_total_mb)
            reason = gpu_busy_reason(need, load) if load else ""
            if reason:
                raise ListenError(
                    f"Сейчас нельзя: {reason}. Подождите, назовите меньше моделей (models) "
                    "или слушайте на процессоре (device=cpu)."
                )
        for name in needed:
            self._models[(name, device)] = self._load(name, device)

    def _load(self, name: str, device: str) -> Any:
        from a2t_lib.accuracy import load_gigaam

        if find_model(name).source == "gigaam":
            return load_gigaam(name, "cpu" if device == "cpu" else None)
        from a2t_lib.config import TranscribeConfig
        from a2t_lib.engine import load_model

        config = TranscribeConfig(
            audio_path=Path("."),
            model=name,
            device="cpu" if device == "cpu" else "auto",
            compute_type="int8" if device == "cpu" else "int8_float16",
        )
        return load_model(config, log=lambda _message: None)

    def hear(
        self,
        name: str,
        device: str,
        cuts: Sequence[Any],
        prompt: str = "",
        language: str = RUSSIAN,
    ) -> list[Any]:
        """Что слышит одна модель в каждом куске: ChunkText с текстом и словами."""
        from a2t_lib.accuracy import ChunkText, _transcribe_batch

        model = self._models[(name, device)]
        if find_model(name).source == "gigaam":
            out: list[Any] = []
            for first in range(0, len(cuts), 8):
                out += _transcribe_batch(model, list(cuts[first : first + 8]), word_timestamps=True)
            return out
        return [ChunkText(self._whisper(model, cut, prompt, language)) for cut in cuts]

    @staticmethod
    def _whisper(model: Any, cut: Any, prompt: str, language: str) -> str:
        from a2t_lib.config import whisper_language

        for hint in (prompt, "") if prompt else ("",):
            segments, _ = model.transcribe(
                cut,
                language=whisper_language(language),
                beam_size=5,
                initial_prompt=hint or None,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            text = " ".join(segment.text.strip() for segment in segments)
            if not hint or not echoes_prompt(text, hint):
                return text
        return text

    def listen(
        self,
        path: Path,
        spans: Sequence[tuple[float, float]],
        *,
        models: Sequence[str] | None = None,
        slow: bool = False,
        prompt: str = "",
        device: str = "auto",
        language: str = RUSSIAN,
    ) -> list[dict[str, Any]]:
        """Для каждого отрезка — что услышала каждая модель и время слов первой из них."""
        names = pick_models(models, device, language)
        self.prepare(names, device)
        raw, loud = self.audio(Path(path))
        total = len(raw) / SAMPLE_RATE
        jobs: list[tuple[int, float, Any, Any]] = []
        for number, (start, end) in enumerate(spans):
            start, end = max(0.0, start), min(total, end)
            if end - start < 0.1:
                raise ListenError(f"Отрезок пуст: запись длится {total:.0f} с")
            for a, b in windows(start, end):
                piece = slice(int(a * SAMPLE_RATE), int(b * SAMPLE_RATE))
                jobs.append((number, a, raw[piece], loud[piece]))
        out: list[dict[str, Any]] = [
            {"start": round(a, 2), "end": round(b, 2), "heard": [], "words": []} for a, b in spans
        ]

        def add(name: str, mode: str, results: Sequence[Any], shift: bool = False) -> None:
            texts: dict[int, list[str]] = {}
            for (number, begin, _raw, _loud), result in zip(jobs, results, strict=True):
                texts.setdefault(number, []).append(result.text or "—")
                if shift:
                    out[number]["words"] += [
                        [text, round(begin + a, 2), round(begin + b, 2)]
                        for text, a, b in result.words
                    ]
            for number, parts in texts.items():
                out[number]["heard"].append(
                    {"model": name, "mode": mode, "text": " / ".join(parts)}
                )

        stretched = [slow_down(raw_cut) for _, _, raw_cut, _ in jobs] if slow else []
        for name in names:
            whisper = find_model(name).source == "whisper"
            if not whisper:
                plain = self.hear(name, device, [job[2] for job in jobs])
                add(name, PLAIN, plain, shift=name == names[0])
            add(name, LOUD, self.hear(name, device, [job[3] for job in jobs], prompt, language))
            if slow:
                add(name, SLOW, self.hear(name, device, stretched, prompt, language))
        return out


# ── Процесс, который держит модели ───────────────────────────────────────────


def _info_path() -> Path:
    return home() / "listener.json"


def _lock() -> FileLock:
    """Держит живой процесс прослушивания; файл с адресом может пережить процесс."""
    return FileLock(home() / "listener.lock")


def _code_version() -> str:
    """Меняется вместе с кодом: после обновления старый процесс будет перезапущен."""
    folder = Path(__file__).resolve().parent
    stamps = [str((folder / name).stat().st_mtime_ns) for name in ("listener.py", "accuracy.py")]
    return hashlib.sha256("|".join(stamps).encode()).hexdigest()[:12]


def _new_address() -> str:
    token = secrets.token_hex(8)
    if sys.platform == "win32":
        return rf"\\.\pipe\audio2text-{token}"
    return str(home() / f"listener-{token}.sock")


@dataclass
class _Server:
    ears: Ears = field(default_factory=Ears)
    busy: threading.Lock = field(default_factory=threading.Lock)
    last: float = field(default_factory=time.monotonic)

    def answer(self, message: dict[str, Any]) -> dict[str, Any]:
        command = message.get("command")
        if command == "status":
            return {"ok": True, "models": self.ears.loaded()}
        if command != "listen":
            return {"ok": False, "error": f"Неизвестная команда {command!r}"}
        try:
            with self.busy:
                result = self.ears.listen(
                    Path(message["audio"]),
                    [(float(a), float(b)) for a, b in message["spans"]],
                    models=message.get("models"),
                    slow=bool(message.get("slow")),
                    prompt=str(message.get("prompt") or ""),
                    device=str(message.get("device") or "auto"),
                    language=str(message.get("language") or RUSSIAN),
                )
            return {"ok": True, "result": result}
        except Exception as exc:
            return {"ok": False, "error": str(exc).strip() or type(exc).__name__}
        finally:
            self.last = time.monotonic()


def serve(idle_s: float = IDLE_S) -> int:
    from multiprocessing.connection import Listener

    lock = _lock()
    # Прежний процесс мог ещё не закрыться.
    deadline = time.monotonic() + 5.0
    while not lock.acquire():
        if time.monotonic() > deadline:
            return 0
        time.sleep(0.1)
    from a2t_lib.hardware import configure_cuda_runtime

    configure_cuda_runtime()
    address, key = _new_address(), secrets.token_hex(16)
    server = _Server()

    def leave() -> None:
        # Файл могут читать прямо сейчас, тогда Windows не даст его удалить. Это не страшно:
        # жив ли процесс, видно по блокировке.
        with contextlib.suppress(OSError):
            _info_path().unlink(missing_ok=True)
        # Обычное завершение ждало бы принимающий поток и выгрузку моделей.
        os._exit(0)

    def watch() -> None:
        while True:
            time.sleep(min(5.0, idle_s))
            if not server.busy.locked() and time.monotonic() - server.last > idle_s:
                leave()

    def talk(connection: Any) -> None:
        with connection:
            try:
                message = json.loads(connection.recv_bytes().decode("utf-8"))
                stop = message.get("command") == "stop"
                answer = {"ok": True} if stop else server.answer(message)
                connection.send_bytes(json.dumps(answer, ensure_ascii=False).encode("utf-8"))
            except (EOFError, OSError, ValueError):
                return
        if stop:
            leave()

    with Listener(address, authkey=key.encode()) as listener:
        write_json(
            _info_path(),
            {"address": address, "key": key, "pid": os.getpid(), "code": _code_version()},
        )
        threading.Thread(target=watch, daemon=True).start()
        while True:
            try:
                connection = listener.accept()
            except Exception:  # чужой или оборванный запрос не должен ронять процесс
                continue
            threading.Thread(target=talk, args=(connection,), daemon=True).start()


def _exchange(info: dict[str, Any], message: dict[str, Any], timeout: float) -> dict[str, Any]:
    from multiprocessing.connection import Client

    with Client(info["address"], authkey=str(info["key"]).encode()) as connection:
        connection.send_bytes(json.dumps(message, ensure_ascii=False).encode("utf-8"))
        if not connection.poll(timeout):
            raise ListenError("Модель не ответила вовремя. Попробуйте отрезок короче.")
        return json.loads(connection.recv_bytes().decode("utf-8"))


def _running() -> dict[str, Any]:
    if not _lock().held_by_someone():
        return {}
    return read_json(_info_path())


def stop() -> bool:
    """Освобождает видеопамять сразу. False — процесс и не был запущен."""
    info = _running()
    if not info:
        return False
    try:
        _exchange(info, {"command": "stop"}, 10)
    except (OSError, EOFError, ListenError):
        return False
    for _ in range(100):
        if not _lock().held_by_someone():
            return True
        time.sleep(0.1)
    return False


def loaded_models() -> list[str]:
    """Какие модели сейчас держит процесс прослушивания (пусто — видеопамять свободна)."""
    info = _running()
    if not info:
        return []
    try:
        answer = _exchange(info, {"command": "status"}, 5)
    except (OSError, EOFError, ListenError):
        return []
    return [model_title(name) for name in answer.get("models", [])]


def request(
    message: dict[str, Any],
    *,
    start: Callable[[], None] | None = None,
    start_timeout: float = START_TIMEOUT_S,
) -> dict[str, Any]:
    """Отправляет запрос процессу прослушивания, при необходимости запуская его."""
    info = _running()
    if info and info.get("code") != _code_version():
        stop()
        info = {}
    if not info:
        output = home() / "listener-output.txt"
        # От прошлого процесса мог остаться файл со старым адресом.
        old = read_json(_info_path()).get("address")
        (start or (lambda: spawn_detached(output, "-m", "a2t_lib.listener")))()
        deadline = time.monotonic() + start_timeout
        while not (info := _running()) or info.get("address") == old:
            if time.monotonic() > deadline:
                raise ListenError(f"Процесс прослушивания не запустился, подробности: {output}")
            time.sleep(0.2)
    try:
        return _exchange(info, message, REPLY_TIMEOUT_S)
    except (OSError, EOFError) as exc:
        raise ListenError(
            "Процесс прослушивания остановился, повторите команду. "
            f"Подробности: {home() / 'listener-output.txt'}"
        ) from exc


def listen(
    audio: Path,
    spans: Sequence[tuple[float, float]],
    *,
    models: Sequence[str] | None = None,
    slow: bool = False,
    prompt: str = "",
    device: str = "auto",
    language: str = RUSSIAN,
) -> list[dict[str, Any]]:
    """Слушает отрезки записи в процессе с загруженными моделями."""
    answer = request(
        {
            "command": "listen",
            "audio": str(Path(audio).resolve()),
            "spans": [list(span) for span in spans],
            "models": list(models) if models else None,
            "slow": slow,
            "prompt": prompt,
            "device": device,
            "language": language,
        }
    )
    if not answer.get("ok"):
        raise ListenError(str(answer.get("error")))
    return answer["result"]


if __name__ == "__main__":
    raise SystemExit(serve())
