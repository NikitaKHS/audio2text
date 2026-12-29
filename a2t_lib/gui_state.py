"""Состояние окна: выбор пользователя в tk-переменных, загрузка и сохранение.

Страницы окна читают и меняют эти переменные, а запуск получает из них готовые параметры
задания — те же, что у команд.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from a2t_lib.arbiter import DEFAULT_ARBITER_MODEL
from a2t_lib.config import DEFAULT_HOTWORDS, DEFAULT_PROMPT, PRESETS
from a2t_lib.diarize import clean_names
from a2t_lib.hypotheses import VOTER_ROLES
from a2t_lib.models import CUSTOM_PROFILE, DEFAULT_PROFILE, find_profile, match_profile
from a2t_lib.settings import load_settings, save_settings
from a2t_lib.summary import DEFAULT_MODEL, DEFAULT_NUM_CTX
from a2t_lib.telegram_bot import MODES

RUSSIAN, QUALITY, FAST = MODES
# Режим → пресет Whisper; у русского режима свои модели.
MODE_PRESETS = {QUALITY: "safe", FAST: "fast"}
SPEAKER_CHOICES: dict[str, str] = {
    "off": "Не делить",
    "auto": "Авто",
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
}
MAX_NAMES = 5
# Поля формы Whisper: имя → (вид, где лежит: config — весь прогон, decode — распознавание).
WHISPER_FIELDS: dict[str, tuple[type, str]] = {
    "device": (str, "config"),
    "device_index": (int, "config"),
    "compute_type": (str, "config"),
    "model": (str, "config"),
    "postprocess": (bool, "config"),
    "save_srt": (bool, "config"),
    "save_plain": (bool, "config"),
    "save_raw": (bool, "config"),
    "save_review": (bool, "config"),
    "resume": (bool, "config"),
    "beam_size": (int, "decode"),
    "best_of": (int, "decode"),
    "no_speech_threshold": (float, "decode"),
    "condition_on_previous_text": (bool, "decode"),
    "vad_filter": (bool, "decode"),
}
WHISPER_COMMON = {
    "device": "auto",
    "device_index": 0,
    "postprocess": True,
    "save_srt": True,
    "save_plain": True,
    "save_raw": True,
    "save_review": True,
    "resume": True,
}


def preset_values(preset: str) -> dict[str, Any]:
    """Значения формы Whisper для пресета."""
    chosen = PRESETS[preset]
    params = chosen["params"]
    decode = {
        name: getattr(params, name)
        for name, (_kind, place) in WHISPER_FIELDS.items()
        if place == "decode"
    }
    return {
        **WHISPER_COMMON,
        "model": chosen["model"],
        "compute_type": chosen["compute_type"],
        **decode,
    }


class State:
    """Все настройки окна. Значения по умолчанию — для первого запуска."""

    def __init__(self, master: tk.Misc, *, diarization_ready: bool = True) -> None:
        saved = load_settings()

        def text(key: str, default: str = "") -> tk.StringVar:
            return tk.StringVar(master, value=str(saved.get(key, default)))

        def flag(key: str, default: bool) -> tk.BooleanVar:
            return tk.BooleanVar(master, value=bool(saved.get(key, default)))

        self.mode = text("mode", RUSSIAN)
        if self.mode.get() not in (RUSSIAN, *MODE_PRESETS):
            self.mode.set(RUSSIAN)
        # Набор моделей появился в версии 3: выбор моделей из старых настроек не переносится,
        # кроме дообученной модели пользователя.
        known = "profile" in saved
        self.profile = text("profile", DEFAULT_PROFILE)
        chosen = find_profile(self.profile.get())
        if chosen is None and self.profile.get() != CUSTOM_PROFILE:
            self.profile.set(DEFAULT_PROFILE)
        base = chosen or find_profile(DEFAULT_PROFILE)
        primary = str(saved.get("primary_model", ""))
        self.checkpoint = tk.StringVar(master, value=primary if primary.endswith(".ckpt") else "")
        own = known and self.profile.get() == CUSTOM_PROFILE
        self.primary = tk.StringVar(
            master, value=primary if own and not primary.endswith(".ckpt") else base.primary
        )
        self.verify = tk.StringVar(
            master, value=str(saved.get("verify_model", "")) if own else base.verify
        )
        voters = [str(name) for name in saved.get("voters", [])] if own else base.voters
        self.voters = [tk.StringVar(master) for _ in VOTER_ROLES]
        self.set_voters(voters)
        self.llm_check = flag("llm_check", False)
        self.llm_model = text("llm_model", DEFAULT_ARBITER_MODEL)

        self.output_dir = text("output_dir")
        self.library_dir = text("library_dir")
        self.dictionary = text("dictionary_path")
        self.corrections = text("corrections_path")
        self.wait_gpu = flag("wait_gpu", True)
        self.appearance = text("appearance", "system")
        self.docx_timestamps = flag("docx_timestamps", True)
        self.summary_model = text("summary_model", DEFAULT_MODEL)
        self.summary_ctx = text("summary_ctx", str(DEFAULT_NUM_CTX))

        diarize = bool(saved.get("diarize", diarization_ready))
        speakers = str(saved.get("speakers", "auto"))
        self.speakers = tk.StringVar(
            master, value=speakers if diarize and speakers in SPEAKER_CHOICES else "off"
        )
        if diarize and speakers not in SPEAKER_CHOICES:
            self.speakers.set("auto")
        self.diarizer = text("diarizer", "auto")
        names = [str(name) for name in saved.get("speaker_names", [])][:MAX_NAMES]
        names += [""] * (MAX_NAMES - len(names))
        self.names = [tk.StringVar(master, value=name) for name in names]

        whisper = dict(saved.get("whisper", {}))
        self.language = tk.StringVar(master, value=str(whisper.get("language", "en")))
        self.prompt = tk.StringVar(master, value=str(whisper.get("prompt", DEFAULT_PROMPT)))
        self.hotwords = tk.StringVar(master, value=str(whisper.get("hotwords", DEFAULT_HOTWORDS)))
        self.preset = tk.StringVar(master, value=str(whisper.get("preset", "safe")))
        if self.preset.get() not in PRESETS:
            self.preset.set("safe")
        self.whisper = {name: tk.StringVar(master) for name in WHISPER_FIELDS}
        self.set_whisper({**preset_values(self.preset.get()), **dict(whisper.get("values", {}))})

    # ── Whisper ──────────────────────────────────────────────────────────────

    def set_whisper(self, values: dict[str, Any]) -> None:
        for name, var in self.whisper.items():
            value = values.get(name)
            var.set(str(int(value)) if isinstance(value, bool) else str(value))

    def choose_preset(self, preset: str) -> None:
        self.preset.set(preset)
        self.set_whisper(preset_values(preset))

    def whisper_values(self) -> dict[str, Any]:
        """Значения формы нужных типов; ValueError с названием поля, если число неверное."""
        out: dict[str, Any] = {}
        for name, (kind, _place) in WHISPER_FIELDS.items():
            raw = self.whisper[name].get().strip().replace(",", ".")
            try:
                out[name] = raw == "1" if kind is bool else kind(raw)
            except ValueError:
                raise ValueError(f"Параметр {name}: нужно число, а не {raw!r}") from None
        return out

    # ── Модели и голоса ──────────────────────────────────────────────────────

    def choose_profile(self, profile_id: str) -> None:
        self.profile.set(profile_id)
        profile = find_profile(profile_id)
        if profile:
            self.primary.set(profile.primary)
            self.verify.set(profile.verify)
            self.set_voters(profile.voters)

    def set_voters(self, names: Sequence[str]) -> None:
        for number, var in enumerate(self.voters):
            var.set(names[number] if number < len(names) else "")

    def voter_names(self) -> list[str]:
        """Выбранные голоса без пустых, повторов и тех, кто уже слушает."""
        listening = ("", self.primary.get(), self.verify.get())
        return [
            name
            for name in dict.fromkeys(var.get() for var in self.voters)
            if name not in listening
        ]

    def models_changed(self) -> None:
        """После ручного выбора моделей: это один из готовых наборов или свой."""
        found = match_profile(self.primary.get(), self.verify.get(), self.voter_names())
        self.profile.set(found.id if found else CUSTOM_PROFILE)

    @property
    def diarize(self) -> bool:
        return self.speakers.get() != "off"

    def visible_names(self) -> int:
        """Сколько полей для имён показать."""
        choice = self.speakers.get()
        return {"off": 0, "auto": 3}.get(choice) or (int(choice) if choice.isdigit() else 0)

    def speaker_names(self) -> list[str]:
        return clean_names([var.get() for var in self.names[: self.visible_names()]])

    # ── Параметры запуска ────────────────────────────────────────────────────

    def job_options(self, mode: str = "") -> dict[str, Any]:
        """Аргументы api.plan_transcription для выбранного режима."""
        mode = mode or self.mode.get()
        common = {
            "speakers": self.speakers.get() if self.diarize else "auto",
            "names": self.speaker_names(),
            "diarize": self.diarize,
            "diarizer": self.diarizer.get(),
            "output_dir": self.output_dir.get().strip(),
            "dictionary": self.dictionary.get().strip(),
            "wait_gpu": self.wait_gpu.get(),
        }
        if mode == RUSSIAN:
            custom = self.profile.get() == CUSTOM_PROFILE
            return {
                **common,
                "mode": "russian",
                "profile": "duo" if custom else self.profile.get(),
                "primary": self.checkpoint.get().strip() or (self.primary.get() if custom else ""),
                "verify": self.verify.get() if custom else "",
                "voters": self.voter_names() if custom else [],
                "corrections": self.corrections.get().strip(),
                "llm_check": self.llm_check.get(),
                "llm_model": self.llm_model.get().strip(),
            }
        preset = MODE_PRESETS[mode]
        # Тонкая настройка относится к основному режиму Whisper; черновик всегда быстрый.
        values = self.whisper_values() if mode == QUALITY else preset_values(preset)
        config = {k: v for k, v in values.items() if WHISPER_FIELDS[k][1] == "config"}
        config["decode"] = {k: v for k, v in values.items() if WHISPER_FIELDS[k][1] == "decode"}
        return {
            **common,
            "mode": "whisper",
            "preset": self.preset.get() if mode == QUALITY else preset,
            "language": self.language.get().strip() or "ru",
            "prompt": self.prompt.get().strip(),
            "hotwords": self.hotwords.get().strip(),
            "whisper": config,
        }

    # ── Сохранение ───────────────────────────────────────────────────────────

    def values(self) -> dict[str, Any]:
        return {
            "mode": self.mode.get(),
            "profile": self.profile.get(),
            "primary_model": self.checkpoint.get().strip() or self.primary.get(),
            "verify_model": self.verify.get(),
            "voters": self.voter_names(),
            "llm_check": self.llm_check.get(),
            "llm_model": self.llm_model.get().strip(),
            "dictionary_path": self.dictionary.get().strip(),
            "corrections_path": self.corrections.get().strip(),
            "output_dir": self.output_dir.get().strip(),
            "library_dir": self.library_dir.get().strip(),
            "diarize": self.diarize,
            "diarizer": self.diarizer.get(),
            "speakers": self.speakers.get() if self.diarize else "auto",
            "speaker_names": [var.get().strip() for var in self.names],
            "wait_gpu": self.wait_gpu.get(),
            "appearance": self.appearance.get(),
            "docx_timestamps": self.docx_timestamps.get(),
            "summary_model": self.summary_model.get().strip(),
            "summary_ctx": self.summary_ctx.get(),
            "whisper": {
                "language": self.language.get().strip(),
                "prompt": self.prompt.get(),
                "hotwords": self.hotwords.get(),
                "preset": self.preset.get(),
                "values": {name: var.get() for name, var in self.whisper.items()},
            },
        }

    def save(self) -> None:
        save_settings(self.values())


def library_folder(state: State, recent: Sequence[Path] = ()) -> Path:
    """Где искать готовые расшифровки: выбранная папка, папка результатов или последних файлов."""
    from a2t_lib.workspace import PROJECT_ROOT

    candidates = [
        state.library_dir.get().strip(),
        state.output_dir.get().strip(),
        str(PROJECT_ROOT / "work"),
        *(str(path.parent) for path in recent),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            return Path(candidate)
    return Path.home() / "Documents"
