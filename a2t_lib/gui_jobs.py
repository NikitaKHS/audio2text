"""Наблюдение за заданиями для окна: отдельный поток читает состояние, окно только рисует."""

from __future__ import annotations

import queue
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from a2t_lib import jobs
from a2t_lib.hardware import GpuLoad, gpu_busy_reason, gpu_load

FAST_S = 0.7
SLOW_S = 2.0
GPU_EVERY_S = 8.0


@dataclass(frozen=True)
class Snapshot:
    """Состояние на момент опроса: задания от новых к старым и загрузка видеокарты."""

    jobs: list[dict[str, Any]] = field(default_factory=list)
    gpu: GpuLoad | None = None

    @property
    def active(self) -> list[dict[str, Any]]:
        """Идущие и ждущие, в порядке очереди."""
        return [job for job in reversed(self.jobs) if job["status"] in jobs.ACTIVE]

    @property
    def finished(self) -> list[dict[str, Any]]:
        return [job for job in self.jobs if job["status"] not in jobs.ACTIVE]


class Watcher(threading.Thread):
    """Опрашивает папку заданий, а видеокарту — реже: nvidia-smi запускается отдельно."""

    def __init__(self, *, limit: int = 30) -> None:
        super().__init__(daemon=True, name="jobs-watcher")
        self.updates: queue.Queue[Snapshot] = queue.Queue()
        self._limit = limit
        self._stop_event = threading.Event()
        self._wake = threading.Event()
        # Окно свёрнуто — опрашивать видеокарту незачем.
        self.visible = True

    def run(self) -> None:
        gpu: GpuLoad | None = None
        since_gpu = GPU_EVERY_S
        while not self._stop_event.is_set():
            if self.visible and since_gpu >= GPU_EVERY_S:
                gpu, since_gpu = gpu_load(), 0.0
            try:
                found = jobs.list_jobs(limit=self._limit)
            except OSError:
                found = []
            snapshot = Snapshot(found, gpu)
            self.updates.put(snapshot)
            pause = FAST_S if snapshot.active else SLOW_S
            since_gpu += pause
            self._wake.wait(pause)
            self._wake.clear()

    def poke(self) -> None:
        """Обновить сразу: пользователь только что что-то запустил или остановил."""
        self._wake.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake.set()

    def latest(self) -> Snapshot | None:
        """Последний снимок, если появился новый."""
        last = None
        while True:
            try:
                last = self.updates.get_nowait()
            except queue.Empty:
                return last


# ── Подписи ──────────────────────────────────────────────────────────────────


def gpu_status(snapshot: Snapshot) -> tuple[str, str]:
    """(текст, цвет) о видеокарте для боковой панели. Пока всё в порядке, подпись не выделяется."""
    if snapshot.gpu is None:
        return "Видеокарта не найдена", "warning"
    if any(job["status"] == jobs.RUNNING and job["kind"] != "download" for job in snapshot.active):
        return "Видеокарта: расшифровка", "accent_text"
    if gpu_busy_reason(load=snapshot.gpu):
        return f"Видеокарта занята: {snapshot.gpu.utilization}%", "warning"
    return "Видеокарта свободна", "text_muted"


def left_text(job: dict[str, Any], now: datetime | None = None) -> str:
    """«осталось ~3 мин» по скорости с начала работы; пусто, если судить рано."""
    progress = float(job.get("progress") or 0)
    started = job.get("running")
    if job["status"] != jobs.RUNNING or not started or not 0.08 <= progress < 1:
        return ""
    try:
        spent = ((now or datetime.now()) - datetime.fromisoformat(started)).total_seconds()
    except ValueError:
        return ""
    left = spent * (1 - progress) / progress
    if left < 50:
        return "осталось меньше минуты"
    return f"осталось ~{round(left / 60)} мин"


def job_line(job: dict[str, Any]) -> str:
    """Что происходит с заданием, одной строкой."""
    parts = [jobs.KIND_TITLES.get(job["kind"], job["kind"])]
    if job["status"] != jobs.RUNNING:
        parts.append(job["status_title"])
    if job.get("phase"):
        parts.append(str(job["phase"]))
    if left := left_text(job):
        parts.append(left)
    return " · ".join(parts)


@dataclass(frozen=True)
class Result:
    """Готовая расшифровка из законченного задания."""

    txt: Path
    audio: Path
    job_id: str
    finished: str


def results(finished: Sequence[dict[str, Any]], limit: int = 12) -> list[Result]:
    """Готовые расшифровки последних заданий, каждая один раз."""
    out: dict[Path, Result] = {}
    for job in finished:
        for item in job.get("files") or ():
            if item.get("status") == jobs.DONE and item.get("txt"):
                txt = Path(item["txt"])
                if txt not in out and txt.is_file():
                    done = str(job.get("finished", ""))
                    out[txt] = Result(txt, Path(item["audio"]), job["id"], done)
        if len(out) >= limit:
            break
    return list(out.values())[:limit]
