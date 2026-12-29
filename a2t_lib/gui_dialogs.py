"""Небольшие окна с вопросами: роли и повторное разделение голосов."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import customtkinter as ctk

from a2t_lib.diarize import ENGINES
from a2t_lib.gui_state import MAX_NAMES, SPEAKER_CHOICES
from a2t_lib.gui_widgets import (
    COLORS,
    FieldCombo,
    PrimaryButton,
    Segmented,
    Text,
    entry,
    set_window_icon,
)

if TYPE_CHECKING:
    from transcribe_gui import TranscribeApp


class Dialog(ctk.CTkToplevel):
    """Окно поверх родителя: Enter — применить, Esc — закрыть."""

    def __init__(self, master, title: str, action: str) -> None:
        super().__init__(master)
        self.title(title)
        set_window_icon(self)
        self.configure(fg_color=COLORS["bg"])
        self.resizable(False, False)
        self.transient(master)
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="both", expand=True, padx=24, pady=(20, 0))
        PrimaryButton(self, text=action, height=38, command=self.apply).pack(
            fill="x", padx=24, pady=(16, 20)
        )
        self.bind("<Return>", lambda _event: self.apply())
        self.bind("<Escape>", lambda _event: self.destroy())
        self.geometry(f"+{master.winfo_rootx() + 120}+{master.winfo_rooty() + 100}")
        self.after(150, self.focus_force)

    def apply(self) -> None:
        raise NotImplementedError


class RolesDialog(Dialog):
    """Новые имена ролей сразу во всей расшифровке."""

    def __init__(
        self, master, names: Sequence[str], on_done: Callable[[dict[str, str]], None]
    ) -> None:
        super().__init__(master, "Переименовать роли", "Переименовать")
        self._on_done = on_done
        self._names = {name: tk.StringVar(self, value=name) for name in names}
        for row, (name, variable) in enumerate(self._names.items()):
            Text(self.body, name, "label", "text_secondary").grid(
                row=row, column=0, sticky="w", pady=4
            )
            entry(self.body, variable, width=240).grid(row=row, column=1, padx=(16, 0), pady=4)

    def apply(self) -> None:
        names = {name: variable.get() for name, variable in self._names.items()}
        self.destroy()
        self._on_done(names)


class SpeakersDialog(Dialog):
    """Разделить голоса заново: другое число людей или другая модель."""

    def __init__(self, app: TranscribeApp, txt: Path) -> None:
        super().__init__(app, "Разделить голоса заново", "Разделить")
        self._app = app
        self._txt = txt
        options = app.options
        choices = {key: title for key, title in SPEAKER_CHOICES.items() if key != "off"}
        count = options.speakers.get()
        self.count = tk.StringVar(self, value=count if count in choices else "auto")
        self.diarizer = tk.StringVar(self, value=options.diarizer.get())
        self.names = [tk.StringVar(self) for _ in range(MAX_NAMES)]
        Text(
            self.body,
            "Текст соберётся заново из распознанного. Ручные правки пропадут, прежняя версия "
            "останется в папке .history.",
            "label",
            "text_secondary",
            wraplength=430,
        ).pack(anchor="w", pady=(0, 14))
        Text(self.body, "Сколько человек говорит", "caption", "text_secondary").pack(anchor="w")
        Segmented(self.body, choices, self.count, command=lambda _value: self._show_names()).pack(
            anchor="w", pady=(4, 8)
        )
        self._names_box = ctk.CTkFrame(self.body, fg_color="transparent")
        self._names_box.pack(fill="x")
        FieldCombo(
            self.body, "Чем делить", self.diarizer, {"auto": "Автоматически", **ENGINES}
        ).pack(fill="x", pady=(8, 0))
        self._show_names()

    def _visible(self) -> int:
        count = self.count.get()
        return int(count) if count.isdigit() else 3

    def _show_names(self) -> None:
        for child in self._names_box.winfo_children():
            child.destroy()
        for i in range(self._visible()):
            entry(self._names_box, self.names[i], f"Имя или роль {i + 1}", width=430).pack(
                fill="x", pady=(0, 6)
            )

    def apply(self) -> None:
        names = [variable.get() for variable in self.names[: self._visible()]]
        if self._app.actions.speakers(
            self._txt, count=self.count.get(), names=names, diarizer=self.diarizer.get()
        ):
            self.destroy()
