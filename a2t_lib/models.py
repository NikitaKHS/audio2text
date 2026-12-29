"""Единый список моделей: зачем нужна, сколько весит, скачана ли, откуда берётся.

Списком пользуются окно программы, командная строка и сервер MCP, поэтому названия,
размеры и наборы моделей нигде не расходятся. Проверки не импортируют PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

# Закреплённый коммит пакета gigaam: в нём есть и v3, и новые v4 / Multilingual-v2.
GIGAAM_COMMIT = "323ca6982c2238f9a7dd728e769dce09e1bcb908"
GIGAAM_URL = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"

PRIMARY = "primary"
VERIFY = "verify"
VOTER = "voter"
ARBITER = "arbiter"
DIARIZE = "diarize"
WHISPER = "whisper"
ROLE_TITLES = {
    PRIMARY: "основная",
    VERIFY: "проверочная",
    VOTER: "голосует в спорных местах",
    ARBITER: "сверка по смыслу",
    DIARIZE: "разделение голосов",
    WHISPER: "Whisper, любые языки",
}

# progress(скачано МБ, всего МБ)
ProgressFn = Callable[[float, float], None]
CancelFn = Callable[[], bool]


@dataclass(frozen=True)
class ModelInfo:
    id: str
    title: str
    roles: tuple[str, ...]
    size_mb: int
    source: str  # gigaam | hf | whisper | pyannote
    note: str
    license: str
    repo: str = ""
    md5: str = ""
    # Дополнительные файлы GigaAM: суффиксы токенизаторов.
    tokenizers: tuple[str, ...] = ()
    # Минимальные версии пакетов: (пакет, версия, чем обновить).
    requires: tuple[str, str, str] | None = None
    gated: bool = False


_NEW_GIGAAM = ("gigaam", "1.0", "setup_accuracy.bat")
_QWEN = ("transformers", "5.13", "setup_accuracy.bat")
_NEMOTRON = ("transformers", "5.22", "setup_accuracy.bat")

MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(
        "v3_e2e_rnnt",
        "GigaAM-v3 RNNT",
        (PRIMARY, VERIFY),
        449,
        "gigaam",
        "Лучше всех ставит точки и запятые, даёт время каждого слова.",
        "MIT",
        md5="2730de7545ac43ad256485a462b0a27a",
        tokenizers=("_tokenizer.model",),
    ),
    ModelInfo(
        "v3_e2e_ctc",
        "GigaAM-v3 CTC",
        (VERIFY,),
        442,
        "gigaam",
        "Быстрая проверка: слышит тихие фразы, которые RNNT иногда пропускает.",
        "MIT",
        md5="367074d6498f426d960b25f49531cf68",
        tokenizers=("_tokenizer.model",),
    ),
    ModelInfo(
        "v4_rnnt",
        "GigaAM-v4 RNNT",
        (PRIMARY, VERIFY, VOTER),
        486,
        "gigaam",
        "Новое поколение (ноябрь 2026): слова слышит точнее v3, но пунктуация слабее.",
        "MIT",
        md5="af1027b4fa8b306c7aa1974e4b740fe0",
        tokenizers=("_raw_tokenizer.model", "_e2e_tokenizer.model"),
        requires=_NEW_GIGAAM,
    ),
    ModelInfo(
        "v4_ctc",
        "GigaAM-v4 CTC",
        (VERIFY, VOTER),
        472,
        "gigaam",
        "Проверка моделью другого устройства: её ошибки реже совпадают с ошибками v3.",
        "MIT",
        md5="7f81bb7c82588bf3f6956e9ca6ce9451",
        requires=_NEW_GIGAAM,
    ),
    ModelInfo(
        "multilingual_v2_rnnt",
        "GigaAM Multilingual-v2",
        (PRIMARY, VERIFY, VOTER),
        1575,
        "gigaam",
        "Меньше всего ошибок на живой и далёкой русской речи по замерам разработчика.",
        "MIT",
        md5="4c24acddcf2f81d512563067b40ca36d",
        tokenizers=("_raw_tokenizer.model", "_e2e_tokenizer.model"),
        requires=_NEW_GIGAAM,
    ),
    ModelInfo(
        "multilingual_large_ctc",
        "GigaAM Multilingual 600M",
        (VERIFY,),
        2342,
        "gigaam",
        "Предыдущая многоязычная модель. Пишет числа словами.",
        "MIT",
        md5="79a9adde50dd7f35bbf70927cb6557d0",
    ),
    ModelInfo(
        "Qwen/Qwen3-ASR-1.7B-hf",
        "Qwen3-ASR 1.7B",
        (VOTER,),
        4076,
        "hf",
        "Устроена совсем иначе, но русскую речь слышит хуже GigaAM.",
        "Apache-2.0",
        repo="Qwen/Qwen3-ASR-1.7B-hf",
        requires=_QWEN,
    ),
    ModelInfo(
        "Qwen/Qwen3-ASR-0.6B-hf",
        "Qwen3-ASR 0.6B",
        (VOTER,),
        1564,
        "hf",
        "Лёгкий вариант Qwen3-ASR.",
        "Apache-2.0",
        repo="Qwen/Qwen3-ASR-0.6B-hf",
        requires=_QWEN,
    ),
    ModelInfo(
        "Qwen/Qwen3.5-4B",
        "Qwen3.5 4B",
        (ARBITER,),
        9319,
        "hf",
        "Языковая модель: в спорных местах выбирает вариант по смыслу.",
        "Apache-2.0",
        repo="Qwen/Qwen3.5-4B",
        requires=_QWEN,
    ),
    ModelInfo(
        "nemotron",
        "Nemotron 3 Diarization",
        (DIARIZE,),
        397,
        "hf",
        "Модель NVIDIA: до 8 голосов, точнее pyannote и втрое быстрее. Токен не нужен.",
        "OpenMDW-1.1",
        repo="nvidia/Nemotron-3-Diarization",
        requires=_NEMOTRON,
    ),
    ModelInfo(
        "pyannote",
        "pyannote community-1",
        (DIARIZE,),
        33,
        "pyannote",
        "Запасной вариант: чаще путает голоса. Нужен бесплатный токен Hugging Face.",
        "CC-BY-4.0",
        repo="pyannote/speaker-diarization-community-1",
        gated=True,
    ),
    ModelInfo(
        "large-v3",
        "Whisper large-v3",
        (WHISPER,),
        3087,
        "whisper",
        "Любые языки; для русского — второе мнение.",
        "MIT",
        repo="Systran/faster-whisper-large-v3",
    ),
    ModelInfo(
        "large-v3-turbo",
        "Whisper large-v3-turbo",
        (WHISPER,),
        1620,
        "whisper",
        "Быстрый Whisper для черновиков.",
        "MIT",
        repo="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    ),
)

_BY_ID = {model.id: model for model in MODELS}


@dataclass(frozen=True)
class Profile:
    """Готовый набор моделей для русского режима."""

    id: str
    title: str
    primary: str
    verify: str
    # Ещё голоса: слово меняется, когда за другой вариант больше моделей, чем за прежний.
    voters: tuple[str, ...]
    note: str

    @property
    def models(self) -> tuple[str, ...]:
        return (self.primary, self.verify, *self.voters)


PROFILES: tuple[Profile, ...] = (
    Profile(
        "max",
        "Четыре модели",
        "v3_e2e_rnnt",
        "v3_e2e_ctc",
        ("v4_rnnt", "multilingual_v2_rnnt"),
        "Точнее всего: слово меняется, если за другой вариант больше моделей.",
    ),
    Profile(
        "vote",
        "Три модели",
        "v3_e2e_rnnt",
        "v3_e2e_ctc",
        ("v4_rnnt",),
        "Слово меняется, если две модели из трёх услышали другое. Меньше видеопамяти.",
    ),
    Profile(
        "duo",
        "Две модели",
        "v3_e2e_rnnt",
        "v3_e2e_ctc",
        (),
        "Расхождения только отмечаются, текст не меняется.",
    ),
    Profile(
        "v4",
        "GigaAM-v4",
        "v4_rnnt",
        "v4_ctc",
        (),
        "Новое поколение без голосования: слова слышит хорошо, но знаки препинания слабее.",
    ),
)
DEFAULT_PROFILE = "max"
# Модели, выбранные пользователем вручную.
CUSTOM_PROFILE = "custom"


def find_model(model_id: str) -> ModelInfo | None:
    return _BY_ID.get(model_id)


def models_for(role: str) -> list[ModelInfo]:
    return [model for model in MODELS if role in model.roles]


def model_title(model_id: str) -> str:
    """Название для людей; у дообученного .ckpt — имя файла."""
    model = find_model(model_id)
    return model.title if model else Path(model_id).name


def find_profile(profile_id: str) -> Profile | None:
    return next((profile for profile in PROFILES if profile.id == profile_id), None)


def match_profile(primary: str, verify: str, voters: Sequence[str] = ()) -> Profile | None:
    """Какому готовому набору соответствует ручной выбор (None — своему)."""
    wanted = (primary, verify, set(voters))
    return next((p for p in PROFILES if (p.primary, p.verify, set(p.voters)) == wanted), None)


# ── Скачана ли модель ────────────────────────────────────────────────────────


def gigaam_cache_dir() -> Path:
    return Path.home() / ".cache" / "gigaam"


def hf_cache_dir() -> Path:
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(name):
            return Path(os.environ[name])
    home = os.environ.get("HF_HOME")
    return Path(home) / "hub" if home else Path.home() / ".cache" / "huggingface" / "hub"


def _snapshot_complete(folder: Path) -> bool:
    if not (folder / "config.json").is_file():
        return False
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        except (OSError, ValueError, KeyError, AttributeError):
            return False
        return bool(shards) and all((folder / shard).is_file() for shard in shards)
    return (folder / "model.bin").is_file() or any(folder.glob("*.safetensors"))


def hf_snapshot(repo: str) -> Path | None:
    """Папка полностью скачанной модели в кэше Hugging Face или None."""
    root = hf_cache_dir() / f"models--{repo.replace('/', '--')}" / "snapshots"
    try:
        folders = sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    return next((folder for folder in folders if _snapshot_complete(folder)), None)


def _gigaam_files(model: ModelInfo) -> list[str]:
    return [f"{model.id}.ckpt", *(f"{model.id}{suffix}" for suffix in model.tokenizers)]


def model_path(model: ModelInfo) -> Path | None:
    """Где лежит скачанная модель; None, если её нет или загрузка не закончена."""
    if model.source == "gigaam":
        folder = gigaam_cache_dir()
        files = [folder / name for name in _gigaam_files(model)]
        return files[0] if all(path.is_file() for path in files) else None
    if model.source == "pyannote":
        from a2t_lib.diarize import default_model_dir, diarization_model_downloaded

        folder = default_model_dir()
        return folder if diarization_model_downloaded(folder) else None
    return hf_snapshot(model.repo)


def is_downloaded(model_id: str) -> bool:
    """True и для дообученного .ckpt, если файл на месте."""
    model = find_model(model_id)
    if model is None:
        return Path(model_id).expanduser().is_file()
    return model_path(model) is not None


def _version_tuple(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for part in text.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def package_problem(model: ModelInfo) -> str:
    """Чего не хватает, чтобы модель работала; пустая строка — всё готово."""
    if model.source == "gigaam" and (find_spec("gigaam") is None or find_spec("torch") is None):
        return "Русский режим не установлен. Запустите setup_accuracy.bat."
    if model.source == "pyannote" and find_spec("pyannote") is None:
        return "Разделение голосов не установлено. Запустите setup_diarization.bat."
    if model.requires is None:
        return ""
    package, minimum, script = model.requires
    try:
        installed = version(package)
    except PackageNotFoundError:
        return f"Не установлен пакет {package}. Запустите {script}."
    if _version_tuple(installed) < _version_tuple(minimum):
        return f"Нужен {package} {minimum} или новее (стоит {installed}). Запустите {script}."
    return ""


def missing_models(model_ids: tuple[str, ...] | list[str]) -> list[ModelInfo]:
    """Какие из моделей придётся скачать (дообученные .ckpt не считаются)."""
    found = [find_model(model_id) for model_id in model_ids]
    return [model for model in found if model is not None and model_path(model) is None]


# ── Загрузка ─────────────────────────────────────────────────────────────────


def _fetch(
    url: str,
    target: Path,
    *,
    md5: str = "",
    progress: Callable[[int], None] | None = None,
    cancel_check: CancelFn | None = None,
) -> None:
    """Скачивает файл через .part: обрыв не оставляет битую модель, докачка продолжается."""
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5()  # контрольная сумма разработчика модели
    done = 0
    if part.exists():
        with part.open("rb") as handle:
            while block := handle.read(1 << 20):
                digest.update(block)
                done += len(block)
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code != 416:  # 416 — файл уже докачан целиком
            raise
        response = None
    if response is not None:
        with response:
            if done and response.status != 206:
                # Сервер не умеет докачку — начинаем заново.
                digest, done = hashlib.md5(), 0
            with part.open("ab" if done else "wb") as out:
                while block := response.read(1 << 20):
                    if cancel_check and cancel_check():
                        raise InterruptedError("Загрузка модели отменена")
                    out.write(block)
                    digest.update(block)
                    done += len(block)
                    if progress:
                        progress(done)
    if md5 and digest.hexdigest() != md5:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Файл {target.name} скачался с ошибкой. Попробуйте ещё раз.")
    os.replace(part, target)


def _download_gigaam(
    model: ModelInfo, progress: ProgressFn | None, cancel_check: CancelFn | None
) -> None:
    folder = gigaam_cache_dir()

    def report(done: int) -> None:
        if progress:
            progress(min(done / 1e6, model.size_mb), model.size_mb)

    # Токенизаторы первыми: модель считается скачанной, только когда на месте все файлы.
    for name in reversed(_gigaam_files(model)):
        if (folder / name).is_file():
            continue
        weights = name.endswith(".ckpt")
        _fetch(
            f"{GIGAAM_URL}/{name}",
            folder / name,
            md5=model.md5 if weights else "",
            progress=report if weights else None,
            cancel_check=cancel_check,
        )


def _folder_mb(folder: Path) -> float:
    total = 0
    for path in folder.rglob("*") if folder.exists() else ():
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
        except OSError:
            continue
    return total / 1e6


def _download_hf(model: ModelInfo, progress: ProgressFn | None) -> None:
    if sys.platform == "win32":
        # Xet иногда зависает на больших файлах в Windows; обычный HTTP стабильнее.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Не установлен huggingface_hub. Запустите setup.bat.") from exc

    blobs = hf_cache_dir() / f"models--{model.repo.replace('/', '--')}" / "blobs"
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(1.0):
            if progress:
                progress(min(_folder_mb(blobs), model.size_mb), model.size_mb)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        snapshot_download(
            repo_id=model.repo,
            # Без .nemo, .gguf и демо-видео: программе нужны только эти файлы.
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "model.bin"],
        )
    finally:
        stop.set()
        watcher.join(timeout=2)


def download_model(
    model_id: str,
    *,
    progress: ProgressFn | None = None,
    cancel_check: CancelFn | None = None,
) -> Path:
    """Скачивает модель, если её ещё нет, и возвращает путь к ней."""
    model = find_model(model_id)
    if model is None:
        known = ", ".join(_BY_ID)
        raise ValueError(f"Неизвестная модель {model_id!r}. Есть: {known}")
    path = model_path(model)
    if path is not None:
        return path
    if model.gated:
        raise RuntimeError(
            f"{model.title} отдаётся только с личным токеном Hugging Face: "
            "запустите setup_diarization.bat и вставьте токен сами."
        )
    if model.source == "gigaam":
        _download_gigaam(model, progress, cancel_check)
    else:
        _download_hf(model, progress)
    path = model_path(model)
    if path is None:
        raise RuntimeError(f"Загрузка {model.title} не завершилась. Попробуйте ещё раз.")
    if progress:
        progress(model.size_mb, model.size_mb)
    return path


def ensure_model(
    model_id: str,
    *,
    log: Callable[[str], None] | None = None,
    cancel_check: CancelFn | None = None,
) -> None:
    """Перед прогоном: понятная ошибка про пакет и загрузка весов с прогрессом в журнал."""
    model = find_model(model_id)
    if model is None:  # путь к дообученному .ckpt или имя вне списка
        return
    problem = package_problem(model)
    if problem:
        raise RuntimeError(f"{model.title}: {problem}")
    if model_path(model) is not None or model.gated:
        return
    if log:
        log(f"Скачиваю {model.title} (около {model.size_mb} МБ, один раз)…")
    shown = [0]

    def report(done: float, total: float) -> None:
        percent = int(done / total * 100) if total else 0
        if log and percent >= shown[0] + 10:
            shown[0] = percent - percent % 10
            log(f"  {model.title}: {shown[0]}%")

    download_model(model_id, progress=report, cancel_check=cancel_check)
