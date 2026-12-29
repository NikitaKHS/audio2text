"""Страница «Команды»: как управлять программой из терминала и через MCP."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import customtkinter as ctk

from a2t_lib import api, listener
from a2t_lib.gui_widgets import (
    COLORS,
    FONTS,
    RADIUS,
    Collapsible,
    IconButton,
    Page,
    SecondaryButton,
    Text,
    icon_text,
)
from a2t_lib.models import model_title
from a2t_lib.workspace import PROJECT_ROOT

if TYPE_CHECKING:
    from transcribe_gui import TranscribeApp

EXAMPLES = (
    'transcribe "C:\\записи\\встреча.m4a" --speakers 3 --names Ведущий Гость Ребёнок',
    "jobs",
    'read "C:\\записи\\встреча_high_accuracy.txt" --only disputed',
    'export "C:\\записи\\встреча_high_accuracy.txt"',
)
COPIED_MS = 1500


def _python() -> str:
    """Интерпретатор программы; pythonw.exe не умеет отвечать через консоль."""
    return sys.executable.replace("pythonw.exe", "python.exe")


def terminal_line(arguments: str) -> str:
    """Строка для терминала, открытого в папке программы."""
    try:
        python = f".\\{Path(_python()).relative_to(PROJECT_ROOT)}"
    except ValueError:
        python = f'& "{_python()}"'
    return f"{python} a2t.py {arguments}"


def mcp_config() -> str:
    """Настройка клиента MCP с путями этого компьютера."""
    server = {"command": _python(), "args": [str(PROJECT_ROOT / "a2t.py"), "mcp"]}
    return json.dumps({"mcpServers": {"audio2text": server}}, ensure_ascii=False, indent=2)


class CopyLine(ctk.CTkFrame):
    """Текст с кнопкой «Копировать»."""

    def __init__(self, master, text: str, *, mono: bool = False) -> None:
        super().__init__(master, fg_color=COLORS["surface"], corner_radius=RADIUS["md"])
        self._text = text
        self.button = IconButton(self, "copy", "⧉", width=30, height=30, command=self._copy)
        self._glyph = self.button.cget("text")
        self.button.pack(side="right", padx=(0, 5), pady=5, anchor="n")
        label = Text(self, text, "label", "text", wrap=True, margin=70)
        if mono:
            label.configure(font=FONTS["mono"])
        label.pack(side="left", fill="x", expand=True, padx=(12, 8), pady=8)

    def _copy(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self._text)
        self.button.configure(text=icon_text("done") or "✓", text_color=COLORS["accent_text"])
        self.after(COPIED_MS, self._restore)

    def _restore(self) -> None:
        if self.button.winfo_exists():
            self.button.configure(text=self._glyph, text_color=COLORS["text_secondary"])


class CommandsPage(Page):
    def __init__(self, master, app: TranscribeApp) -> None:
        super().__init__(
            master,
            "Команды",
            "Программой можно управлять без окна: из терминала или из другой программы через MCP.",
        )
        self.app = app
        self._terminal(
            self.section(
                "Из терминала",
                "Откройте терминал в папке программы, скопируйте строку и поменяйте под себя.",
            )
        )
        self._mcp(
            self.section(
                "Через MCP",
                "Те же команды получает любая программа с поддержкой MCP. Звук остаётся на "
                "компьютере, но текст, который она читает и правит, может уйти в её сервис.",
            )
        )
        self._memory(
            self.section(
                "Модели в памяти",
                "После переслушивания они ещё 10 минут занимают видеопамять. Перед игрой их "
                "можно выгрузить сразу.",
            )
        )
        self._commands(self.section("Все команды", "Параметры покажет a2t.py <команда> --help."))

    @staticmethod
    def _terminal(body: ctk.CTkFrame) -> None:
        CopyLine(body, str(PROJECT_ROOT), mono=True).pack(fill="x")
        for arguments in EXAMPLES:
            CopyLine(body, terminal_line(arguments), mono=True).pack(fill="x", pady=(8, 0))

    @staticmethod
    def _mcp(body: ctk.CTkFrame) -> None:
        CopyLine(body, mcp_config(), mono=True).pack(fill="x")

    def _memory(self, body: ctk.CTkFrame) -> None:
        self.free_btn = SecondaryButton(body, text="Выгрузить", width=110, command=self._free)
        self.free_btn.pack(side="left")
        self.held = Text(body, "", "label", "text_muted")
        self.held.pack(side="left", padx=12)

    def _commands(self, body: ctk.CTkFrame) -> None:
        def build(box: ctk.CTkFrame) -> None:
            box.grid_columnconfigure(1, weight=1)
            for i, command in enumerate(api.COMMANDS):
                Text(box, command.name, "caption").grid(
                    row=i, column=0, sticky="nw", padx=(8, 16), pady=2
                )
                Text(box, command.title, "caption", "text_secondary").grid(
                    row=i, column=1, sticky="w", pady=2
                )

        Collapsible(body, f"Показать все {len(api.COMMANDS)}", build).pack(fill="x")

    def shown(self) -> None:
        held = listener.loaded_models()
        self.free_btn.configure(state="normal" if held else "disabled")
        self.held.configure(
            text=", ".join(model_title(name) for name in held) if held else "Сейчас ничего"
        )

    def _free(self) -> None:
        listener.stop()
        self.shown()
