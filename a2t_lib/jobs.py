"""Фоновые задания: расшифровка, пересчёт голосов, второе мнение, загрузка моделей.

Задание — папка `.a2t/jobs/<id>` с файлами job.json (что сделать), state.json (как идёт)
и log.txt. Работает отдельный процесс с пониженным приоритетом: команда запускает
задание и сразу получает ответ, а окно программы показывает тот же ход работы. Если
компьютер выключили, задание продолжится с контрольной точки через resume().
"""

from __future__ import annotations

import secrets
import shutil
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from a2t_lib.workspace import FileLock, gpu_lock, home, read_json, spawn_detached, write_json

QUEUED = "queued"
WAITING = "waiting_gpu"
RUNNING = "running"
DONE = "done"
ERROR = "error"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"
ACTIVE = (QUEUED, WAITING, RUNNING)
STATUS_TITLES = {
    QUEUED: "в очереди",
    WAITING: "ждёт видеокарту",
    RUNNING: "идёт",
    DONE: "готово",
    ERROR: "ошибка",
    CANCELLED: "отменено",
    INTERRUPTED: "прервано",
}
KIND_TITLES = {
    "transcribe": "Расшифровка",
    "speakers": "Разделение голосов",
    "opinion": "Второе мнение",
    "download": "Загрузка моделей",
    "summary": "Резюме",
}
# Кто запустил задание. Окно показывает и чужие задания, но с пометкой.
WINDOW, BOT, API = "window", "bot", "api"
ORIGIN_TITLES = {WINDOW: "", BOT: "из Telegram", API: "по команде"}
# Процессу нужно время, чтобы запуститься и взять блокировку.
START_GRACE_S = 20.0
KEEP_FINISHED = 40
LOG_TAIL_LINES = 12

Handler = Callable[["JobContext"], None]


class JobError(ValueError):
    """Ошибка, которую стоит показать как есть."""


def jobs_dir() -> Path:
    return home() / "jobs"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _job_dir(job_id: str) -> Path:
    folder = jobs_dir() / job_id
    if not job_id or Path(job_id).name != job_id or not (folder / "job.json").is_file():
        raise JobError(f"Нет задания {job_id!r}. Список: команда jobs.")
    return folder


def _spawn(folder: Path) -> None:
    spawn_detached(folder / "output.txt", "-m", "a2t_lib.jobs", folder.name)


def start(
    kind: str, params: dict[str, Any], *, title: str, origin: str = API, spawn: bool = True
) -> dict[str, Any]:
    """Создаёт задание и запускает его в отдельном процессе."""
    if kind not in KIND_TITLES:
        raise JobError(f"Неизвестный вид задания: {kind}")
    prune()
    # По номерам задания сортируются, поэтому он начинается с года.
    job_id = f"{datetime.now():%y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    folder = jobs_dir() / job_id
    folder.mkdir(parents=True)
    job = {"id": job_id, "kind": kind, "title": title, "origin": origin, "params": params}
    write_json(folder / "job.json", job)
    write_json(folder / "state.json", {"status": QUEUED, "created": _now(), "progress": 0.0})
    if spawn:
        _spawn(folder)
    return status(job_id)


def resume(job_id: str, *, spawn: bool = True) -> dict[str, Any]:
    """Повторно запускает прерванное, отменённое или упавшее задание с того же места."""
    folder = _job_dir(job_id)
    if status(job_id)["status"] in ACTIVE:
        raise JobError("Задание уже выполняется.")
    (folder / "cancel").unlink(missing_ok=True)
    state = read_json(folder / "state.json")
    keep = {key: state[key] for key in ("created", "files") if key in state}
    write_json(folder / "state.json", {**keep, "status": QUEUED, "progress": 0.0, "again": _now()})
    if spawn:
        _spawn(folder)
    return status(job_id)


def cancel(job_id: str) -> dict[str, Any]:
    """Просит задание остановиться; сделанное остаётся в контрольной точке."""
    folder = _job_dir(job_id)
    if status(job_id)["status"] in ACTIVE:
        (folder / "cancel").write_text(_now(), encoding="utf-8")
    return status(job_id)


def forget(job_id: str) -> None:
    """Убирает запись о законченном задании. Расшифровка и контрольная точка остаются."""
    folder = _job_dir(job_id)
    if status(job_id)["status"] in ACTIVE:
        raise JobError("Задание ещё выполняется: сначала остановите его.")
    shutil.rmtree(folder, ignore_errors=True)


def _alive(folder: Path, state: dict[str, Any]) -> bool:
    if FileLock(folder / "lock").held_by_someone():
        return True
    # Процесс ещё не успел взять блокировку.
    started = str(state.get("again") or state.get("created") or "")
    try:
        age = (datetime.now() - datetime.fromisoformat(started)).total_seconds()
    except ValueError:
        return False
    return state.get("status") == QUEUED and age < START_GRACE_S


def status(job_id: str, *, log_lines: int = LOG_TAIL_LINES) -> dict[str, Any]:
    folder = _job_dir(job_id)
    job = read_json(folder / "job.json")
    state = read_json(folder / "state.json")
    if state.get("status") in ACTIVE and not _alive(folder, state):
        # Файл мог обновиться между чтением и проверкой: процесс как раз закончил.
        state = read_json(folder / "state.json")
        if state.get("status") in ACTIVE:
            state["status"] = INTERRUPTED
            state["error"] = _crash_reason(folder)
    out = {
        "id": job_id,
        "kind": job.get("kind", ""),
        "title": job.get("title", ""),
        "origin": job.get("origin", ""),
        **state,
        "status_title": STATUS_TITLES.get(str(state.get("status")), ""),
    }
    if log_lines:
        out["log"] = _tail(folder / "log.txt", log_lines)
    return out


def _tail(path: Path, lines: int) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def _crash_reason(folder: Path) -> str:
    last = [line for line in _tail(folder / "output.txt", 20) if line.strip()]
    hint = "Процесс остановился, не закончив. Команда resume продолжит с контрольной точки."
    return f"{hint} Последнее сообщение: {last[-1]}" if last else hint


def list_jobs(*, active_only: bool = False, limit: int = 20) -> list[dict[str, Any]]:
    """Задания от новых к старым, без журналов."""
    try:
        names = sorted((p.name for p in jobs_dir().iterdir() if p.is_dir()), reverse=True)
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for name in names:
        try:
            item = status(name, log_lines=0)
        except JobError:
            continue
        if not active_only or item["status"] in ACTIVE:
            out.append(item)
        if len(out) >= limit:
            break
    return out


def prune(keep: int = KEEP_FINISHED) -> None:
    """Удаляет записи о давно законченных заданиях; результаты лежат отдельно."""
    finished = [job for job in list_jobs(limit=10_000) if job["status"] not in ACTIVE]
    for job in finished[keep:]:
        shutil.rmtree(jobs_dir() / job["id"], ignore_errors=True)


# ── Процесс задания ──────────────────────────────────────────────────────────


@dataclass
class JobContext:
    """Что видит обработчик задания: параметры, журнал, ход работы, отмена."""

    id: str
    params: dict[str, Any]
    folder: Path
    state: dict[str, Any] = field(default_factory=dict)
    _written: float = 0.0
    _guard: threading.Lock = field(default_factory=threading.Lock)

    def log(self, message: str) -> None:
        with (self.folder / "log.txt").open("a", encoding="utf-8", newline="\n") as out:
            out.write(f"{datetime.now():%H:%M:%S} {message.strip()}\n")

    def cancelled(self) -> bool:
        return (self.folder / "cancel").exists()

    def update(self, *, force: bool = True, **values: Any) -> None:
        """force=False — частые обновления хода работы: на диск не чаще раза в секунду."""
        with self._guard:
            self.state.update(values)
            now = time.monotonic()
            if not force and now - self._written < 1.0:
                return
            self._written = now
            write_json(self.folder / "state.json", self.state)

    def progress(self, fraction: float, phase: str = "") -> None:
        values: dict[str, Any] = {"progress": round(min(1.0, max(0.0, fraction)), 4)}
        if phase:
            values["phase"] = phase
        self.update(force=False, **values)

    def wait_turn(self, need_mb: int, *, wait_gpu: bool) -> FileLock:
        """Очередь: сначала задания, начатые раньше, затем свободная видеокарта."""
        from a2t_lib.hardware import wait_for_gpu

        lock = gpu_lock()
        told = False
        while True:
            if self.cancelled():
                raise InterruptedError("Задание отменено")
            older = any(
                job["id"] < self.id and job["kind"] != "download"
                for job in list_jobs(active_only=True)
            )
            if not older and lock.acquire():
                break
            if not told:
                told = True
                self.log("Жду, пока закончится другая расшифровка…")
            time.sleep(2.0)
        try:
            if wait_gpu:
                self.update(status=WAITING, phase="Ожидание видеокарты")
                wait_for_gpu(need_mb, log=self.log, cancel_check=self.cancelled)
            # Начало самой работы, без ожидания: по нему считается, сколько осталось.
            self.update(status=RUNNING, phase="", running=_now())
        except BaseException:
            lock.release()
            raise
        return lock


def run_job(job_id: str, handlers: dict[str, Handler]) -> int:
    """Выполняет задание в текущем процессе и записывает итог в state.json."""
    folder = _job_dir(job_id)
    job = read_json(folder / "job.json")
    context = JobContext(job_id, dict(job.get("params") or {}), folder)
    context.state = read_json(folder / "state.json")
    with FileLock(folder / "lock"):
        context.update(status=QUEUED, started=_now(), error="")
        try:
            handlers[str(job["kind"])](context)
        except InterruptedError as exc:
            context.log(str(exc) or "Отменено")
            context.update(status=CANCELLED, finished=_now(), phase="")
            return 0
        except Exception as exc:
            reason = str(exc).strip() or type(exc).__name__
            context.log(f"Ошибка: {reason}")
            traceback.print_exc()
            context.update(status=ERROR, error=reason, finished=_now(), phase="")
            return 1
        context.update(status=DONE, progress=1.0, finished=_now(), phase="")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from a2t_lib.job_handlers import HANDLERS

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("Использование: python -m a2t_lib.jobs <id>")
        return 2
    return run_job(args[0], HANDLERS)


if __name__ == "__main__":
    raise SystemExit(main())
