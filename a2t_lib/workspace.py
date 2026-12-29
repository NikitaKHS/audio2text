"""Служебная папка программы: где лежат фоновые задания и кто сейчас занимает видеокарту.

По умолчанию это `.a2t` в папке проекта (переменная A2T_HOME меняет место). В %APPDATA%
класть нельзя: приложения в упаковке MSIX видят там собственную копию, и окно программы не
узнало бы о заданиях, которые они запустили.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def home() -> Path:
    custom = os.environ.get("A2T_HOME")
    return Path(custom).expanduser() if custom else PROJECT_ROOT / ".a2t"


def write_json(path: Path, value: Any) -> None:
    """Атомарная запись; Windows не даёт заменить файл, пока его кто-то читает — повторяем."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 19:
                temp.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def read_json(path: Path) -> dict[str, Any]:
    """Содержимое файла или пустой словарь, если его нет или он повреждён."""
    for _ in range(3):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            time.sleep(0.05)
            continue
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}
    return {}


class FileLock:
    """Блокировка файла на время жизни процесса: при сбое система снимает её сама."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._handle: BinaryIO | None = None

    def acquire(self) -> bool:
        """True, если блокировка наша; ждать здесь не нужно — вызывающий опрашивает сам."""
        if self._handle is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        handle.close()

    def held_by_someone(self) -> bool:
        """Держит ли блокировку живой процесс (в том числе этот)."""
        if self._handle is not None:
            return True
        if not self.path.exists():
            return False
        if self.acquire():
            self.release()
            return False
        return True

    def __enter__(self) -> FileLock:
        # held_by_someone() в другом процессе занимает файл на мгновение.
        for _ in range(20):
            if self.acquire():
                return self
            time.sleep(0.05)
        raise BlockingIOError(f"Файл {self.path.name} занят другим процессом")

    def __exit__(self, *_exc: object) -> None:
        self.release()


def gpu_lock() -> FileLock:
    """Одна тяжёлая работа за раз: окно, фоновые задания и повторное прослушивание."""
    return FileLock(home() / "gpu.lock")


# ── Процессы, которые переживают того, кто их запустил ───────────────────────


def _background_flags(breakaway: bool) -> int:
    if sys.platform != "win32":
        return 0
    flags = (
        subprocess.CREATE_NO_WINDOW
        | subprocess.CREATE_NEW_PROCESS_GROUP
        | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    )
    return flags | subprocess.CREATE_BREAKAWAY_FROM_JOB if breakaway else flags


def _launch(output: Path, arguments: Sequence[str]) -> None:
    with output.open("ab") as out:
        for breakaway in (True, False):
            try:
                subprocess.Popen(
                    [sys.executable, "-X", "utf8", *arguments],
                    cwd=PROJECT_ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=out,
                    creationflags=_background_flags(breakaway),
                    start_new_session=sys.platform != "win32",
                )
                return
            except PermissionError:  # группа процессов не разрешает отделяться
                if not breakaway:
                    raise


def spawn_detached(output: Path, *arguments: str) -> None:
    """Запускает `python <arguments>` отдельно от текущей программы, с низким приоритетом.

    Клиент MCP при выходе может закрыть сервер вместе с его потомками. Поэтому процесс
    создаёт посредник (этот же модуль), который сразу завершается: в дереве процессов
    сервера рабочего процесса уже нет, и расшифровка продолжается.
    """
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, A2T_HOME=str(home().resolve()), PYTHONUNBUFFERED="1")
    subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "a2t_lib.workspace", str(output), *arguments],
        cwd=PROJECT_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=60,
        check=True,
    )


if __name__ == "__main__":
    _launch(Path(sys.argv[1]), sys.argv[2:])
