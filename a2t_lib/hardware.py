"""Обнаружение GPU, проверка её занятости и рекомендации без загрузки модели."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

_DLL_DIRECTORY_HANDLES: list[object] = []
_CUDA_LIBRARIES: list[object] = []
_CUDA_STATUS: CudaRuntimeStatus | None = None


@dataclass(frozen=True)
class CudaRuntimeStatus:
    ready: bool
    missing: tuple[str, ...] = ()
    directories: tuple[str, ...] = ()


def configure_cuda_runtime() -> CudaRuntimeStatus:
    """Добавляет DLL из NVIDIA PyPI-пакетов и проверяет реальную загрузку runtime."""
    global _CUDA_STATUS
    if _CUDA_STATUS is not None:
        return _CUDA_STATUS
    if sys.platform != "win32":
        _CUDA_STATUS = CudaRuntimeStatus(ready=True)
        return _CUDA_STATUS

    candidates = [
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / component / "bin"
        for component in ("cublas", "cudnn", "cuda_nvrtc")
    ]
    directories = [path for path in candidates if path.is_dir()]
    for directory in directories:
        directory_text = str(directory)
        if directory_text not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = directory_text + os.pathsep + os.environ.get("PATH", "")
        try:
            handle = os.add_dll_directory(directory_text)
            _DLL_DIRECTORY_HANDLES.append(handle)
        except (AttributeError, FileNotFoundError, OSError):
            pass

    missing: list[str] = []
    for library_name in ("cublas64_12.dll", "cudnn64_9.dll"):
        try:
            _CUDA_LIBRARIES.append(ctypes.WinDLL(library_name))
        except OSError:
            missing.append(library_name)
    _CUDA_STATUS = CudaRuntimeStatus(
        ready=not missing,
        missing=tuple(missing),
        directories=tuple(str(path) for path in directories),
    )
    return _CUDA_STATUS


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    driver: str = ""
    memory_total_mb: int = 0
    memory_free_mb: int = 0
    compute_capability: str = ""
    runtime_ready: bool = False
    compute_types: tuple[str, ...] = ()

    @property
    def memory_total_gb(self) -> float:
        return self.memory_total_mb / 1024

    def summary(self) -> str:
        memory = f" · {self.memory_total_gb:.0f} ГБ VRAM" if self.memory_total_mb else ""
        state = " · CUDA готова" if self.runtime_ready else " · CUDA runtime не найден"
        return f"GPU {self.index}: {self.name}{memory}{state}"


def _creation_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def detect_gpus() -> list[GpuInfo]:
    """Возвращает NVIDIA GPU из nvidia-smi, дополняя статусом CTranslate2."""
    runtime = configure_cuda_runtime()
    cuda_count = 0
    compute_types: tuple[str, ...] = ()
    try:
        import ctranslate2

        cuda_count = ctranslate2.get_cuda_device_count()
        if cuda_count:
            compute_types = tuple(sorted(ctranslate2.get_supported_compute_types("cuda")))
    except Exception:
        pass

    command = [
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=True,
            creationflags=_creation_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return [
            GpuInfo(
                index=index,
                name="NVIDIA GPU",
                runtime_ready=runtime.ready,
                compute_types=compute_types,
            )
            for index in range(cuda_count)
        ]

    gpus: list[GpuInfo] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            index = int(parts[0])
            total = int(parts[3])
            free = int(parts[4])
        except ValueError:
            continue
        gpus.append(
            GpuInfo(
                index=index,
                name=parts[1],
                driver=parts[2],
                memory_total_mb=total,
                memory_free_mb=free,
                compute_capability=parts[5],
                runtime_ready=index < cuda_count and runtime.ready,
                compute_types=compute_types if index < cuda_count else (),
            )
        )
    return gpus


# ── Занята ли видеокарта ─────────────────────────────────────────────────────

# Доля полной мощности: игра — от 30 % и выше, видео в браузере и рабочий стол — до 5 %.
BUSY_UTILIZATION = 15
# Память под вычисления сверх самих весов: пакет из восьми фрагментов по 22 с. По замерам
# уходит 0,7–1,1 ГБ. Большой запас вреден: на карте с 8 ГБ задание ждало бы зря, а если
# памяти всё же не хватит, пакет уменьшится сам.
WORKING_MEMORY_MB = 1_500
WEIGHTS_MARGIN = 1.1
# В меню и на загрузке уровня игра почти не грузит видеокарту, поэтому одного
# спокойного замера мало.
FREE_CHECKS = 3
QUICK_CHECKS = 3
FREE_CHECK_PAUSE_S = 20.0


@dataclass(frozen=True)
class GpuLoad:
    # Процент от полной мощности, а не от текущей частоты (см. gpu_load).
    utilization: int
    memory_free_mb: int
    memory_total_mb: int


def gpu_load(index: int = 0) -> GpuLoad | None:
    """Текущая загрузка видеокарты; None — NVIDIA нет или драйвер не ответил.

    Драйвер считает загрузку от текущей частоты: в покое карта работает на 240 МГц из
    3100, и обычный рабочий стол показывает 20–50 %. Поэтому загрузка умножается на долю
    частоты.
    """
    command = [
        "nvidia-smi",
        f"--id={index}",
        "--query-gpu=utilization.gpu,memory.free,memory.total,clocks.sm,clocks.max.sm",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=True,
            creationflags=_creation_flags(),
        )
        fields = [part.strip() for part in result.stdout.split(",")]
        used, free, total = (int(part) for part in fields[:3])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    try:
        clock, full = int(fields[3]), int(fields[4])
        used = round(used * min(1.0, clock / full))
    except (IndexError, ValueError, ZeroDivisionError):
        pass  # старый драйвер частоту не сообщает
    return GpuLoad(used, free, total)


def memory_needed_mb(weights_mb: Iterable[int]) -> int:
    """Сколько видеопамяти нужно моделям, загруженным одновременно."""
    return int(sum(weights_mb) * WEIGHTS_MARGIN) + WORKING_MEMORY_MB


def gpu_busy_reason(need_mb: int = WORKING_MEMORY_MB, load: GpuLoad | None = None) -> str:
    """Почему сейчас не стоит занимать видеокарту; пустая строка — можно запускать."""
    load = load or gpu_load()
    if load is None:
        return ""
    if load.utilization >= BUSY_UTILIZATION:
        return f"видеокарта занята другой программой на {load.utilization}%"
    # На карте, где моделям не хватит памяти никогда, ждать бессмысленно.
    if load.memory_free_mb < need_mb <= load.memory_total_mb:
        return (
            f"свободно {load.memory_free_mb / 1024:.1f} ГБ видеопамяти, "
            f"нужно около {need_mb / 1024:.1f} ГБ"
        )
    return ""


def wait_for_gpu(
    need_mb: int = WORKING_MEMORY_MB,
    *,
    log: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    pause: Callable[[float], None] = time.sleep,
) -> None:
    """Ждёт, пока видеокарта освободится (закончится игра). Отмена — InterruptedError."""
    # Нагрузку только что закончившегося задания драйвер показывает ещё пару секунд.
    for _ in range(QUICK_CHECKS):
        if not gpu_busy_reason(need_mb):
            return
        pause(2.0)
    free = 0
    shown = ""
    while True:
        if cancel_check and cancel_check():
            raise InterruptedError("Ожидание видеокарты отменено")
        reason = gpu_busy_reason(need_mb)
        if not reason:
            free += 1
            if free >= FREE_CHECKS:
                return
        else:
            free = 0
            if log and not shown:
                log(f"Жду видеокарту: {reason}")
            shown = reason
        for _ in range(int(FREE_CHECK_PAUSE_S)):
            if cancel_check and cancel_check():
                raise InterruptedError("Ожидание видеокарты отменено")
            pause(1.0)
