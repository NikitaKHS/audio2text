"""Страница «Модели»: что скачано, что используется, что можно добавить."""

from __future__ import annotations

from typing import TYPE_CHECKING

import customtkinter as ctk

from a2t_lib.diarize import resolve_engine
from a2t_lib.gui_actions import size_text
from a2t_lib.gui_jobs import Snapshot
from a2t_lib.gui_state import QUALITY
from a2t_lib.gui_widgets import COLORS, Page, SecondaryButton, Text
from a2t_lib.models import (
    ARBITER,
    DIARIZE,
    MODELS,
    VOTER,
    WHISPER,
    ModelInfo,
    is_downloaded,
    package_problem,
)

if TYPE_CHECKING:
    from transcribe_gui import TranscribeApp

STATE_WIDTH = 116
INSTALLERS = {"pyannote": "setup_diarization.bat"}


def _groups() -> list[tuple[str, str, list[ModelInfo]]]:
    gigaam = [model for model in MODELS if model.source == "gigaam"]
    extra = [
        model
        for model in MODELS
        if model.source == "hf" and (VOTER in model.roles or ARBITER in model.roles)
    ]
    voices = [model for model in MODELS if DIARIZE in model.roles]
    whisper = [model for model in MODELS if WHISPER in model.roles]
    return [
        (
            "Русская речь",
            "GigaAM от Сбера. Какие модели работают вместе, решает набор.",
            gigaam,
        ),
        ("Кто говорит", "Делят запись по голосам. Достаточно одной.", voices),
        ("Другие языки", "Whisper от OpenAI. Для русского годится как второе мнение.", whisper),
        ("Дополнительно", "Можно не скачивать: пригодятся только в своём наборе моделей.", extra),
    ]


class ModelRow(ctk.CTkFrame):
    def __init__(self, master, app: TranscribeApp, model: ModelInfo) -> None:
        super().__init__(master, fg_color="transparent")
        self.model = model
        self._app = app
        self._shown: tuple[str, str, str] = ("", "", "")
        # Одна ширина у подписи и кнопки: размеры моделей стоят ровным столбцом.
        self.state_lbl = Text(self, "", "caption", width=STATE_WIDTH)
        self.button = SecondaryButton(
            self, text="", width=STATE_WIDTH, height=30, command=self._press
        )
        texts = ctk.CTkFrame(self, fg_color="transparent")
        texts.pack(side="left", fill="x", expand=True)
        Text(texts, model.title, "body").pack(anchor="w")
        Text(texts, model.note, "caption", "text_muted", wrap=True).pack(anchor="w", fill="x")
        self.size_lbl = Text(self, size_text(model.size_mb), "caption", "text_muted", anchor="e")
        self.size_lbl.pack(side="right", padx=(12, 20))

    def _press(self) -> None:
        if self._shown[2] == "Скачать":
            self._app.actions.download(self.model.id)
        else:
            requires = self.model.requires
            script = INSTALLERS.get(self.model.source) or (
                requires[2] if requires else "setup_accuracy.bat"
            )
            self._app.actions.install(script)

    def show(self, *, used: bool, loading: str) -> None:
        """loading — «45%», если модель сейчас скачивается."""
        ready = is_downloaded(self.model.id)
        problem = package_problem(self.model)
        state, tone, button = "", "text_muted", ""
        if loading:
            state, tone = f"скачивается {loading}", "accent_text"
        elif problem or (self.model.gated and not ready):
            button = "Установить"
        elif not ready:
            button = "Скачать"
        elif used:
            state, tone = "используется", "accent_text"
        else:
            state = "скачана"
        if (state, tone, button) == self._shown:
            return
        self._shown = (state, tone, button)
        self.state_lbl.pack_forget()
        self.button.pack_forget()
        if state:
            self.state_lbl.configure(text=state, text_color=COLORS[tone])
            self.state_lbl.pack(side="right", before=self.size_lbl)
        if button:
            self.button.configure(text=button)
            self.button.pack(side="right", before=self.size_lbl)


class ModelsPage(Page):
    def __init__(self, master, app: TranscribeApp) -> None:
        super().__init__(
            master,
            "Модели",
            "Скачиваются один раз и работают без интернета. Чего не хватает, программа докачает "
            "при первом запуске.",
        )
        self.app = app
        SecondaryButton(
            self.head, text="Выбрать набор", width=0, command=lambda: app.show_page("settings")
        ).pack(side="right", anchor="n")
        self.rows: list[ModelRow] = []
        for title, note, models in _groups():
            body = self.section(title, note)
            for number, model in enumerate(models):
                row = ModelRow(body, app, model)
                row.pack(fill="x", pady=(14 if number else 0, 0))
                self.rows.append(row)
        self._downloads: dict[str, str] | None = None
        self.shown()

    def _used(self) -> set[str]:
        options = self.app.options
        names = {options.primary.get(), options.verify.get(), *options.voter_names()}
        if options.llm_check.get():
            names.add(options.llm_model.get())
        if options.diarize:
            names.add(resolve_engine(options.diarizer.get()))
        if options.mode.get() == QUALITY:
            names.add(options.whisper["model"].get())
        return names

    def shown(self) -> None:
        used = self._used()
        downloads = self._downloads or {}
        for row in self.rows:
            row.show(used=row.model.id in used, loading=downloads.get(row.model.title, ""))

    def show(self, snapshot: Snapshot) -> None:
        downloads = {
            title: f"{float(job.get('progress') or 0):.0%}"
            for job in snapshot.active
            if job["kind"] == "download"
            for title in str(job["title"]).split(", ")
        }
        if downloads != self._downloads:
            self._downloads = downloads
            self.shown()
