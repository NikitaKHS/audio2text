"""Telegram-бот: принимает записи и отвечает расшифровкой, пока открыто приложение.

Работает через long polling, поэтому не нужны белый IP и открытые порты. Отвечает только
пользователям из белого списка. Сетевой код на urllib, без сторонних зависимостей.
"""

from __future__ import annotations

import json
import mimetypes
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Облачный Bot API отдаёт ботам файлы только до 20 МБ; локальный сервер — до 2 ГБ.
CLOUD_API = "https://api.telegram.org"
CLOUD_FILE_LIMIT = 20 * 1024 * 1024
MESSAGE_LIMIT = 4000
PROGRESS_INTERVAL_S = 8.0

MEDIA_EXTENSIONS = {
    ".m4a",
    ".mp3",
    ".wav",
    ".ogg",
    ".oga",
    ".opus",
    ".flac",
    ".aac",
    ".amr",
    ".wma",
    ".webm",
    ".mp4",
    ".mkv",
    ".mov",
    ".3gp",
}

# Режимы расшифровки: одни и те же в окне и в боте.
MODES = {"russian": "Русская речь", "quality": "Любой язык", "fast": "Черновик"}

LogFn = Callable[[str], None]
# transcribe(audio, mode, output_dir, progress(fraction 0..1)) -> путь к итоговому TXT
TranscribeFn = Callable[[Path, str, Path, Callable[[float], None]], Path]


def config_path() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "audio2text" / "telegram.json"


def default_download_dir() -> Path:
    return Path.home() / "Documents" / "audio2text-bot"


@dataclass
class BotConfig:
    token: str = ""
    allowed_ids: list[int] = field(default_factory=list)
    api_base: str = CLOUD_API
    enabled: bool = False
    default_mode: str = "russian"
    download_dir: str = ""

    @property
    def is_local_server(self) -> bool:
        return self.api_base.rstrip("/") != CLOUD_API

    def resolved_download_dir(self) -> Path:
        return Path(self.download_dir) if self.download_dir else default_download_dir()

    @classmethod
    def load(cls, path: Path | None = None) -> BotConfig:
        path = path or config_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        cfg.allowed_ids = [int(x) for x in cfg.allowed_ids]
        return cfg

    def save(self, path: Path | None = None) -> None:
        path = path or config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


def parse_allowed_ids(text: str) -> list[int]:
    """«123, 456 789» → [123, 456, 789]; мусор отбрасывается."""
    ids: list[int] = []
    for part in text.replace(",", " ").replace(";", " ").split():
        try:
            ids.append(int(part))
        except ValueError:
            continue
    return ids


def extract_media(message: dict[str, Any]) -> tuple[str, str, int] | None:
    """Возвращает (file_id, имя файла, размер) для голосового, аудио, видео или документа."""
    for kind in ("voice", "audio", "video", "video_note", "document"):
        media = message.get(kind)
        if not media:
            continue
        if kind == "document":
            mime = str(media.get("mime_type", ""))
            suffix = Path(str(media.get("file_name", ""))).suffix.lower()
            # Часть телефонов отправляет m4a/mp3 как application/octet-stream.
            is_media = mime.startswith(("audio/", "video/")) or mime == "application/ogg"
            if not (is_media or suffix in MEDIA_EXTENSIONS):
                return None
        name = media.get("file_name") or f"{kind}_{message.get('message_id', 0)}"
        if "." not in name:
            ext = mimetypes.guess_extension(str(media.get("mime_type", ""))) or ".ogg"
            name += ext
        return str(media["file_id"]), _safe_name(name), int(media.get("file_size") or 0)
    return None


def _safe_name(name: str) -> str:
    cleaned = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip()
    return cleaned or "audio"


def split_message(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Режет длинный текст по строкам, чтобы уложиться в лимит сообщения Telegram."""
    parts: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) > limit:
            parts.append(current)
            current = ""
        current += line
    if current.strip():
        parts.append(current)
    return parts


@dataclass
class Job:
    chat_id: int
    file_id: str
    file_name: str
    file_size: int
    mode: str
    status_message_id: int | None = None


class TelegramApi:
    def __init__(self, token: str, api_base: str = CLOUD_API, timeout: float = 60) -> None:
        self.base = f"{api_base.rstrip('/')}/bot{token}"
        self.file_base = f"{api_base.rstrip('/')}/file/bot{token}"
        self.timeout = timeout

    def call(self, method: str, http_timeout: float | None = None, **params: Any) -> Any:
        data = urllib.parse.urlencode(
            {
                k: json.dumps(v) if isinstance(v, (dict, list)) else v
                for k, v in params.items()
                if v is not None
            }
        ).encode()
        request = urllib.request.Request(f"{self.base}/{method}", data=data)
        return self._send(request, http_timeout)

    def _send(self, request: urllib.request.Request, timeout: float | None) -> Any:
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                payload = json.loads(exc.read().decode("utf-8"))
            except ValueError:
                raise RuntimeError(f"Telegram HTTP {exc.code}") from exc
        if not payload.get("ok"):
            raise RuntimeError(str(payload.get("description", "Ошибка Telegram API")))
        return payload.get("result")

    def send_document(self, chat_id: int, path: Path, caption: str = "") -> None:
        boundary = uuid.uuid4().hex
        body = bytearray()
        for name, value in (("chat_id", str(chat_id)), ("caption", caption)):
            body += (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            ).encode()
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="document"; '
            f'filename="{path.name}"\r\nContent-Type: application/octet-stream\r\n\r\n'
        ).encode()
        body += path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(
            f"{self.base}/sendDocument",
            data=bytes(body),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self._send(request, 300)

    def download(self, file_path: str, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Локальный сервер в режиме --local возвращает абсолютный путь на диске.
        local = Path(file_path)
        if local.is_absolute() and local.is_file():
            target.write_bytes(local.read_bytes())
            return target
        url = f"{self.file_base}/{urllib.parse.quote(file_path)}"
        with urllib.request.urlopen(url, timeout=600) as response, target.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        return target


class TelegramBot:
    """Опрос Telegram в одном потоке, расшифровка по очереди — в другом."""

    def __init__(
        self,
        config: BotConfig,
        transcribe: TranscribeFn,
        log: LogFn | None = None,
        api: TelegramApi | None = None,
    ) -> None:
        self.config = config
        self.api = api or TelegramApi(config.token, config.api_base)
        self._transcribe = transcribe
        self._log = log or (lambda _m: None)
        self._stop = threading.Event()
        self._jobs: queue.Queue[Job] = queue.Queue()
        self._modes: dict[int, str] = {}
        self._threads: list[threading.Thread] = []
        self.username = ""

    # ── lifecycle ────────────────────────────────────────────────────────────

    def start(self) -> None:
        me = self.api.call("getMe", http_timeout=15)
        self.username = str(me.get("username", ""))
        for target in (self._poll_loop, self._work_loop):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self._threads.append(thread)
        self._log(f"[Бот] @{self.username} запущен")

    def stop(self) -> None:
        self._stop.set()

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads) and not self._stop.is_set()

    # ── polling ──────────────────────────────────────────────────────────────

    def _poll_loop(self) -> None:
        offset = 0
        while not self._stop.is_set():
            try:
                updates = self.api.call(
                    "getUpdates",
                    http_timeout=40,
                    offset=offset,
                    timeout=30,
                    allowed_updates=["message"],
                )
            except Exception as exc:
                self._log(f"[Бот] нет связи с Telegram: {exc}")
                self._stop.wait(10)
                continue
            for update in updates or []:
                offset = max(offset, int(update["update_id"]) + 1)
                message = update.get("message")
                if message:
                    try:
                        self.handle_message(message)
                    except Exception as exc:
                        self._log(f"[Бот] ошибка обработки сообщения: {exc}")

    def _reply(self, chat_id: int, text: str) -> int | None:
        try:
            result = self.api.call("sendMessage", chat_id=chat_id, text=text)
            return int(result["message_id"])
        except Exception as exc:
            self._log(f"[Бот] не удалось отправить сообщение: {exc}")
            return None

    def _edit(self, chat_id: int, message_id: int | None, text: str) -> None:
        if message_id is None:
            return
        try:
            self.api.call("editMessageText", chat_id=chat_id, message_id=message_id, text=text)
        except Exception:
            pass  # «message is not modified» и сетевые сбои не критичны для статуса

    def handle_message(self, message: dict[str, Any]) -> None:
        chat_id = int(message["chat"]["id"])
        user_id = int(message.get("from", {}).get("id", 0))
        text = str(message.get("text", "")).strip()

        if user_id not in self.config.allowed_ids:
            self._log(f"[Бот] отклонён пользователь {user_id}")
            self._reply(
                chat_id,
                f"Доступ закрыт. Ваш Telegram ID: {user_id}\n"
                "Добавьте его в audio2text → Настройки → Telegram-бот.",
            )
            return

        if text.startswith("/start") or text.startswith("/help"):
            self._reply(
                chat_id,
                "Пришлите запись (аудио, голосовое или видео) — я расшифрую её на ПК "
                "и пришлю текст.\n\n"
                f"Режим сейчас: {MODES[self._mode(chat_id)]}\n"
                "/russian — русская речь, /quality — любой язык, /fast — черновик\n"
                "/status — очередь",
            )
            return
        if text.lstrip("/") in MODES:
            self._modes[chat_id] = text.lstrip("/")
            self._reply(chat_id, f"Режим: {MODES[text.lstrip('/')]}")
            return
        if text.startswith("/status"):
            self._reply(chat_id, f"В очереди: {self._jobs.qsize()}")
            return

        media = extract_media(message)
        if media is None:
            self._reply(chat_id, "Пришлите аудио, голосовое сообщение или видео.")
            return
        file_id, name, size = media
        if size > CLOUD_FILE_LIMIT and not self.config.is_local_server:
            self._reply(
                chat_id,
                f"Файл {size / 1048576:.0f} МБ больше лимита Telegram для ботов (20 МБ). "
                "Сожмите запись или включите локальный Bot API сервер в настройках.",
            )
            return
        job = Job(chat_id, file_id, name, size, self._mode(chat_id))
        position = self._jobs.qsize() + 1
        job.status_message_id = self._reply(
            chat_id, f"Принято: {name}\nРежим: {MODES[job.mode]} · в очереди: {position}"
        )
        self._jobs.put(job)
        self._log(f"[Бот] в очереди: {name} ({MODES[job.mode]})")

    def _mode(self, chat_id: int) -> str:
        return self._modes.get(chat_id, self.config.default_mode)

    # ── work ─────────────────────────────────────────────────────────────────

    def _work_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._jobs.get(timeout=1)
            except queue.Empty:
                continue
            try:
                self._run_job(job)
            except Exception as exc:
                self._log(f"[Бот] ошибка: {exc}")
                self._edit(job.chat_id, job.status_message_id, f"Ошибка: {job.file_name}")
                self._reply(job.chat_id, f"Не удалось расшифровать {job.file_name}:\n{exc}")

    def _run_job(self, job: Job) -> None:
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        work_dir = self.config.resolved_download_dir() / f"{stamp}_{Path(job.file_name).stem}"
        self._edit(job.chat_id, job.status_message_id, f"Скачиваю {job.file_name}…")
        info = self.api.call("getFile", file_id=job.file_id)
        audio = self.api.download(str(info["file_path"]), work_dir / job.file_name)

        last_sent = 0.0

        def progress(fraction: float) -> None:
            nonlocal last_sent
            now = time.monotonic()
            if now - last_sent >= PROGRESS_INTERVAL_S:
                last_sent = now
                self._edit(
                    job.chat_id,
                    job.status_message_id,
                    f"Расшифровка {job.file_name}: {int(fraction * 100)}%",
                )

        self._edit(job.chat_id, job.status_message_id, f"Расшифровка {job.file_name}…")
        self._log(f"[Бот] расшифровка: {job.file_name}")
        result = self._transcribe(audio, job.mode, work_dir, progress)
        self._edit(job.chat_id, job.status_message_id, f"Готово: {job.file_name}")
        self.deliver(job.chat_id, result)
        self._log(f"[Бот] отправлено: {result.name}")

    def deliver(self, chat_id: int, result: Path) -> None:
        """Короткий текст — сообщением, всегда — файлом."""
        plain = result.with_name(result.stem + "_plain.txt")
        text = plain.read_text(encoding="utf-8") if plain.is_file() else ""
        parts = split_message(text)
        if 0 < len(parts) <= 2:
            for part in parts:
                self._reply(chat_id, part)
        self.api.send_document(chat_id, result, caption="Расшифровка с таймкодами")
