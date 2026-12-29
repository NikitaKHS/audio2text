"""Черновик резюме сессии через локальную LLM (Ollama).

Расшифровка уходит только на http://localhost:11434 — адреса вне этого компьютера
отклоняются, системный прокси не используется. Длинная запись режется на части:
заметки по каждой части → (при необходимости) слияние заметок → итоговое резюме.
Чистая логика (разбивка, промпты) не трогает сеть; HTTP — в OllamaClient.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

OLLAMA_URL = "http://127.0.0.1:11434"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

# qwen3:14b (Q4_K_M ≈ 9.3 ГБ) — сильный русский и запас VRAM под контекст 16K на 16 ГБ.
SUMMARY_MODELS: dict[str, str] = {
    "qwen3:14b": "Qwen3 14B · лучший баланс для русского (≈10 ГБ)",
    "gemma4:12b": "Gemma 4 12B · альтернатива (≈8 ГБ)",
    "qwen3:8b": "Qwen3 8B · быстрее, слабее (≈6 ГБ)",
}
DEFAULT_MODEL = "qwen3:14b"
CONTEXT_SIZES = [8192, 16384, 32768]
DEFAULT_NUM_CTX = 16384

DRAFT_HEADER = "Черновик, сгенерирован автоматически — проверьте"
TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "summary_template.md"

# Русский текст в токенайзерах Qwen/Gemma — примерно 2.5–3.5 символа на токен; берём с запасом.
CHARS_PER_TOKEN = 2.5
OUTPUT_RESERVE_TOKENS = 2048
PROMPT_OVERHEAD_TOKENS = 400
MIN_CHUNK_CHARS = 2000
REQUEST_TIMEOUT = 900.0

INSTALL_HINT = (
    "Резюме создаётся локальной моделью через Ollama — запись не покидает компьютер.\n\n"
    "1. Скачайте и установите Ollama: https://ollama.com/download\n"
    "2. Запустите Ollama (значок появится в трее).\n"
    "3. В командной строке скачайте модель (однократно, ~9 ГБ):\n"
    "   ollama pull {model}\n"
    "4. Нажмите «Резюме сессии» ещё раз."
)

DEFAULT_TEMPLATE = """## Основные темы
- 3–7 пунктов: о чём говорили, в порядке появления

## Запрос клиента
- С чем клиент пришёл и чего хочет от работы — его словами, если звучало

## Ключевые цитаты
- [ЧЧ:ММ:СС] «дословная цитата» — кто сказал (если понятно)

## Договорённости и домашнее задание
- Что решили, о чём договорились, что клиент делает до следующей встречи
- Если ничего не звучало — напиши «не обсуждалось»
"""

SYSTEM_PROMPT = (
    "Ты помогаешь психологу готовить черновые заметки по расшифровке сессии. "
    "Пиши только по-русски, кратко и нейтрально. Используй только то, что есть в тексте: "
    "ничего не додумывай, не ставь диагнозов и не давай рекомендаций. "
    "Цитаты приводи дословно и с таймкодом [ЧЧ:ММ:СС], взятым из ближайшей строки расшифровки. "
    "Расшифровка сделана автоматически и может содержать ошибки распознавания. "
    "Отвечай в Markdown строго по шаблону, без вступлений и заключений."
)

_RANGE_RE = re.compile(r"^\[(\d{1,2}:\d{2}:\d{2})(?:\.\d+)?\s*->\s*[\d:.]+\]\s*")
_CLOCK_RE = re.compile(r"^\[(\d{1,2}:\d{2}:\d{2})(?:\.\d+)?\]\s*")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TRANSCRIPT_SUFFIXES = ("_high_accuracy", "_final")

ProgressFn = Callable[[int, int, str], None]
LogFn = Callable[[str], None]
CancelFn = Callable[[], bool]


class SummaryError(RuntimeError):
    """Ошибка, которую стоит показать пользователю как есть."""


class OllamaUnavailable(SummaryError):
    pass


class ModelMissing(SummaryError):
    pass


# ── Чистая логика ───────────────────────────────────────────────────────────


def check_local_url(url: str) -> str:
    """Пропускает только http(s) на этот компьютер; всё остальное — ValueError."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or (parts.hostname or "") not in LOCAL_HOSTS:
        raise ValueError(f"Резюме работает только с локальной Ollama (localhost), а не {url!r}")
    return url.strip().rstrip("/")


def compact_transcript(content: str) -> list[str]:
    """Строки расшифровки с короткими таймкодами [ЧЧ:ММ:СС]; заголовок «# …» отбрасывается."""
    lines: list[str] = []
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = _RANGE_RE.sub(lambda m: f"[{_pad_clock(m.group(1))}] ", line)
        line = _CLOCK_RE.sub(lambda m: f"[{_pad_clock(m.group(1))}] ", line)
        lines.append(line.rstrip())
    return lines


def _pad_clock(clock: str) -> str:
    h, m, s = clock.split(":")
    return f"{int(h):02d}:{m}:{s}"


def chunk_budget_chars(num_ctx: int, template: str) -> int:
    """Сколько символов расшифровки влезает в один запрос вместе с шаблоном и ответом."""
    template_tokens = len(template) / CHARS_PER_TOKEN
    available = num_ctx - OUTPUT_RESERVE_TOKENS - PROMPT_OVERHEAD_TOKENS - template_tokens
    return max(MIN_CHUNK_CHARS, int(available * CHARS_PER_TOKEN))


def chunk_lines(lines: Sequence[str], max_chars: int) -> list[str]:
    """Жадно склеивает строки в части не длиннее max_chars; длинную строку режет по словам."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in lines:
        for piece in _split_long(line, max_chars):
            extra = len(piece) + (1 if current else 0)
            if current and size + extra > max_chars:
                chunks.append("\n".join(current))
                current, size = [], 0
                extra = len(piece)
            current.append(piece)
            size += extra
    if current:
        chunks.append("\n".join(current))
    return chunks


def _split_long(line: str, max_chars: int) -> list[str]:
    if len(line) <= max_chars:
        return [line]
    pieces: list[str] = []
    current = ""
    for word in line.split():
        candidate = f"{current} {word}" if current else word
        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def build_single_prompt(transcript: str, template: str) -> str:
    return (
        "Составь резюме психологической сессии по расшифровке ниже. "
        "Заполни шаблон, сохранив его заголовки.\n\n"
        f"ШАБЛОН:\n{template.strip()}\n\n"
        f"РАСШИФРОВКА:\n{transcript}"
    )


def build_partial_prompt(chunk: str, index: int, total: int, template: str) -> str:
    return (
        f"Это часть {index} из {total} расшифровки одной сессии. "
        "Составь заметки только по этой части, по разделам шаблона. "
        "Раздел, о котором в этой части ничего нет, оставь с пометкой «—». "
        "Цитаты бери дословно, с таймкодами.\n\n"
        f"ШАБЛОН:\n{template.strip()}\n\n"
        f"РАСШИФРОВКА (часть {index} из {total}):\n{chunk}"
    )


def build_merge_prompt(notes: Sequence[str], template: str) -> str:
    joined = "\n\n".join(f"### Заметки {i}\n{n.strip()}" for i, n in enumerate(notes, 1))
    return (
        "Ниже заметки по последовательным частям одной сессии. Объедини их в одни заметки "
        "по тем же разделам шаблона: убери повторы, сохрани порядок тем, "
        "дословные цитаты и их таймкоды.\n\n"
        f"ШАБЛОН:\n{template.strip()}\n\n"
        f"ЗАМЕТКИ:\n{joined}"
    )


def build_final_prompt(notes: Sequence[str], template: str) -> str:
    joined = "\n\n".join(f"### Часть {i}\n{n.strip()}" for i, n in enumerate(notes, 1))
    return (
        "Ниже заметки по частям одной психологической сессии, в хронологическом порядке. "
        "Составь из них итоговое резюме всей сессии строго по шаблону: объедини повторы, "
        "оставь 5–10 самых показательных цитат с их таймкодами, ничего не добавляй от себя.\n\n"
        f"ШАБЛОН:\n{template.strip()}\n\n"
        f"ЗАМЕТКИ ПО ЧАСТЯМ:\n{joined}"
    )


def group_notes(notes: Sequence[str], max_chars: int) -> list[list[str]]:
    """Делит заметки на группы, каждая из которых влезает в один запрос (минимум по две)."""
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for note in notes:
        if current and size + len(note) > max_chars and len(current) >= 2:
            groups.append(current)
            current, size = [], 0
        current.append(note)
        size += len(note)
    if current:
        if len(current) == 1 and groups:
            groups[-1].append(current[0])
        else:
            groups.append(current)
    return groups


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def has_model(name: str, available: Sequence[str]) -> bool:
    name = name.strip()
    return name in available or (":" not in name and f"{name}:latest" in available)


def render_summary(body: str, *, source_name: str, model: str, when: datetime) -> str:
    return (
        f"**{DRAFT_HEADER}**\n\n"
        f"# Резюме сессии — {source_name}\n\n"
        f"_Модель: {model} · {when:%d.%m.%Y %H:%M} · локально, без интернета_\n\n"
        f"{body.strip()}\n"
    )


def summary_paths(transcript_path: Path) -> dict[str, Path]:
    """<stem>_summary.md / .docx рядом с расшифровкой; stem — без _final/_high_accuracy."""
    transcript_path = Path(transcript_path)
    stem = transcript_path.stem
    for suffix in _TRANSCRIPT_SUFFIXES:
        if stem.endswith(suffix) and len(stem) > len(suffix):
            stem = stem[: -len(suffix)]
            break
    folder = transcript_path.parent
    return {"md": folder / f"{stem}_summary.md", "docx": folder / f"{stem}_summary.docx"}


def load_template(path: Path | None = None) -> str:
    path = Path(path or TEMPLATE_PATH)
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return DEFAULT_TEMPLATE
    return text or DEFAULT_TEMPLATE


def ensure_template_file(path: Path | None = None) -> Path:
    """Создаёт файл шаблона со значениями по умолчанию, если его ещё нет."""
    path = Path(path or TEMPLATE_PATH)
    if not path.is_file():
        path.write_text(DEFAULT_TEMPLATE, encoding="utf-8")
    return path


# ── Ollama HTTP ─────────────────────────────────────────────────────────────


def _no_proxy_open(request: urllib.request.Request, timeout: float):
    # Без системного прокси: текст сессии не должен уходить даже на прокси-сервер.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(request, timeout=timeout)


class OllamaClient:
    def __init__(
        self,
        base_url: str = OLLAMA_URL,
        *,
        timeout: float = REQUEST_TIMEOUT,
        open_fn: Callable[..., Any] = _no_proxy_open,
    ) -> None:
        self.base_url = check_local_url(base_url)
        self.timeout = timeout
        self._open = open_fn

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method="POST" if data is not None else "GET",
            headers={"Content-Type": "application/json"},
        )
        with self._open(request, timeout=timeout or self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def list_models(self) -> list[str]:
        try:
            data = self._request("/api/tags", timeout=5.0)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                raise SummaryError(f"Ollama ответила ошибкой: {exc}") from exc
            raise OllamaUnavailable("Ollama не запущена или не установлена") from exc
        return [m.get("name", "") for m in data.get("models", [])]

    def chat(self, model: str, system: str, user: str, num_ctx: int) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "options": {"num_ctx": num_ctx, "temperature": 0.2},
        }
        try:
            data = self._request("/api/chat", payload)
        except urllib.error.HTTPError as exc:
            detail = _http_detail(exc)
            if exc.code == 400 and "think" in detail.lower():
                # Модель без режима рассуждений: повторяем без параметра think.
                payload.pop("think")
                data = self._request("/api/chat", payload)
            else:
                raise SummaryError(f"Ollama: {detail or exc}") from exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            raise OllamaUnavailable("Связь с Ollama прервалась") from exc
        return strip_thinking(str(data.get("message", {}).get("content", "")))


def _http_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", "replace")
        return str(json.loads(body).get("error", body))
    except (OSError, ValueError, AttributeError):
        return str(exc)


# ── Оркестрация ─────────────────────────────────────────────────────────────


def summarize_transcript(
    content: str,
    *,
    client: OllamaClient,
    model: str = DEFAULT_MODEL,
    num_ctx: int = DEFAULT_NUM_CTX,
    template: str = DEFAULT_TEMPLATE,
    progress: ProgressFn | None = None,
    log: LogFn | None = None,
    cancel_check: CancelFn | None = None,
) -> str:
    """Возвращает тело резюме (Markdown, без шапки-черновика)."""
    model = model.strip() or DEFAULT_MODEL
    available = client.list_models()
    if not has_model(model, available):
        raise ModelMissing(
            f"Модель {model} не скачана в Ollama.\n\n"
            f"Выполните в командной строке:\n   ollama pull {model}"
        )

    lines = compact_transcript(content)
    if not lines:
        raise SummaryError("Расшифровка пустая — резюмировать нечего")
    budget = chunk_budget_chars(num_ctx, template)
    chunks = chunk_lines(lines, budget)
    total_steps = 1 if len(chunks) == 1 else len(chunks) + 1
    step = 0

    def ask(prompt: str, label: str) -> str:
        nonlocal step
        if cancel_check and cancel_check():
            raise InterruptedError("Остановлено пользователем")
        if progress:
            progress(step, total_steps, label)
        if log:
            log(f"[Резюме] {label}")
        answer = client.chat(model, SYSTEM_PROMPT, prompt, num_ctx)
        step += 1
        if not answer:
            raise SummaryError("Модель вернула пустой ответ")
        return answer

    if len(chunks) == 1:
        body = ask(build_single_prompt(chunks[0], template), "Составляем резюме")
    else:
        notes = [
            ask(
                build_partial_prompt(chunk, i, len(chunks), template), f"Часть {i} из {len(chunks)}"
            )
            for i, chunk in enumerate(chunks, 1)
        ]
        # Заметки не влезают в один запрос — сливаем группами, пока не влезут.
        while sum(len(n) for n in notes) > budget and len(notes) > 1:
            groups = group_notes(notes, budget)
            if len(groups) == len(notes):
                break
            total_steps += len(groups)
            notes = [ask(build_merge_prompt(g, template), "Объединяем заметки") for g in groups]
        body = ask(build_final_prompt(notes, template), "Итоговое резюме")
    if progress:
        progress(total_steps, total_steps, "Готово")
    return body


def save_summary(transcript_path: Path, markdown: str) -> list[Path]:
    """Пишет <stem>_summary.md и, если установлен python-docx, <stem>_summary.docx."""
    paths = summary_paths(transcript_path)
    paths["md"].write_text(markdown, encoding="utf-8")
    saved = [paths["md"]]
    try:
        saved.append(save_summary_docx(markdown, paths["docx"]))
    except ImportError:
        pass
    return saved


def save_summary_docx(markdown: str, out_path: Path) -> Path:
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(12)
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading:
            doc.add_heading(_strip_md(heading.group(2)), level=min(len(heading.group(1)), 3))
        elif re.match(r"^\s*[-*]\s+", line):
            doc.add_paragraph(_strip_md(re.sub(r"^\s*[-*]\s+", "", line)), style="List Bullet")
        else:
            paragraph = doc.add_paragraph()
            run = paragraph.add_run(_strip_md(line))
            if line.startswith("**") and line.endswith("**"):
                run.bold = True
            elif line.startswith("_") and line.endswith("_"):
                run.italic = True
    out_path = Path(out_path)
    doc.save(str(out_path))
    return out_path


def _strip_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)
    return text.strip()
