"""Окно программы. Расшифровка идёт в фоновых заданиях, окно показывает их ход.

Поэтому окно не зависает, закрытие не прерывает работу, а задания, запущенные командами,
видны рядом с вашими. Разделы — модули a2t_lib/gui_*.py.
"""

from __future__ import annotations

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk

from a2t_lib import jobs
from a2t_lib.api import VERSION
from a2t_lib.diarize import diarization_installed
from a2t_lib.dnd import DnDMixin, enable_file_drop
from a2t_lib.document import DocumentError, open_document
from a2t_lib.gui_actions import Actions
from a2t_lib.gui_commands import CommandsPage
from a2t_lib.gui_dialogs import SpeakersDialog
from a2t_lib.gui_jobs import Snapshot, Watcher, gpu_status
from a2t_lib.gui_library import LibraryPage
from a2t_lib.gui_models import ModelsPage
from a2t_lib.gui_run import RunPage
from a2t_lib.gui_settings import SettingsPage
from a2t_lib.gui_state import State
from a2t_lib.gui_widgets import (
    COLORS,
    NavItem,
    Page,
    Text,
    apply_theme,
    enable_cyrillic_shortcuts,
    set_window_icon,
)
from a2t_lib.notify import notify_finished, should_notify
from a2t_lib.review_window import ReviewWindow
from a2t_lib.settings import load_settings
from a2t_lib.telegram_bot import BotConfig

POLL_MS = 200
KEY_O, KEY_S = 79, 83

# Раздел → (значок, подпись, страница).
PAGES: dict[str, tuple[str, str, type[Page]]] = {
    "run": ("mic", "Расшифровка", RunPage),
    "library": ("library", "Готовые", LibraryPage),
    "models": ("models", "Модели", ModelsPage),
    "commands": ("commands", "Команды", CommandsPage),
    "settings": ("settings", "Настройки", SettingsPage),
}


def _seconds(job: dict[str, object]) -> float:
    """Сколько шло задание, без ожидания видеокарты."""
    try:
        start = datetime.fromisoformat(str(job.get("running") or job.get("started")))
        return (datetime.fromisoformat(str(job["finished"])) - start).total_seconds()
    except (KeyError, ValueError):
        return 0.0


class TranscribeApp(ctk.CTk, DnDMixin):
    def __init__(self) -> None:
        apply_theme(str(load_settings().get("appearance") or "system"))
        super().__init__()
        self.title("audio2text")
        self.geometry("1280x860")
        self.minsize(1040, 660)
        self.configure(fg_color=COLORS["bg"])
        set_window_icon(self)

        self.options = State(self, diarization_ready=diarization_installed())
        self.actions = Actions(self)
        self.watcher = Watcher()
        self.snapshot = Snapshot([])
        self.pages: dict[str, Page] = {}
        self.current = ""
        self._review: ReviewWindow | None = None
        # Задания этого окна: о них уведомляем и про них спрашиваем при закрытии.
        self._own: set[str] = set()
        # Все идущие задания, и чужие тоже: об окончании каждого узнают страницы.
        self._running: set[str] = set()
        self._poll_id: str | None = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self.show_page("run")

        enable_file_drop(self, self._on_drop)
        self.bind("<Control-o>", lambda _event: self._pick_files())
        self.bind("<Control-Return>", lambda _event: self._start())
        enable_cyrillic_shortcuts(self, {KEY_O: self._pick_files, KEY_S: self._save_review})
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.watcher.start()
        self._poll()
        if BotConfig.load().enabled:
            # Бот живёт на странице настроек: без неё он бы не запустился.
            self.after(300, lambda: self.page("settings"))

    # ── Разделы ──────────────────────────────────────────────────────────────

    def _build_sidebar(self) -> None:
        side = ctk.CTkFrame(self, fg_color=COLORS["sidebar"], corner_radius=0, width=208)
        side.grid(row=0, column=0, sticky="nsew")
        side.pack_propagate(False)
        Text(side, "audio2text", "h2").pack(anchor="w", padx=20, pady=(26, 16))
        self.nav: dict[str, NavItem] = {}
        for page_id, (icon, title, _page) in PAGES.items():
            item = NavItem(side, icon, title, lambda page_id=page_id: self.show_page(page_id))
            item.pack(fill="x", padx=10, pady=1)
            self.nav[page_id] = item
        Text(side, f"Версия {VERSION}", "caption", "text_muted").pack(
            side="bottom", anchor="w", padx=20, pady=(0, 18)
        )
        self.gpu_lbl = Text(side, "", "caption", "text_muted")
        self.gpu_lbl.pack(side="bottom", anchor="w", padx=20)

    def page(self, page_id: str) -> Page:
        """Страница создаётся при первом обращении: окно открывается быстрее."""
        if page_id not in self.pages:
            page = PAGES[page_id][2](self, self)
            self.pages[page_id] = page
            if hasattr(page, "show"):
                page.show(self.snapshot)
        return self.pages[page_id]

    def show_page(self, page_id: str) -> None:
        page = self.page(page_id)
        if page_id != self.current:
            if self.current:
                self.pages[self.current].grid_forget()
                self.nav[self.current].select(False)
            self.current = page_id
            self.nav[page_id].select(True)
            page.grid(row=0, column=1, sticky="nsew")
        if hasattr(page, "shown"):
            page.shown()

    def _pick_files(self) -> None:
        self.show_page("run")
        self.pages["run"].pick_files()

    def _start(self) -> None:
        if self.current == "run":
            self.pages["run"].start()

    def _on_drop(self, files: list[Path]) -> None:
        if files:
            self.show_page("run")
            self.pages["run"].add_files(files)

    # ── Проверка текста ──────────────────────────────────────────────────────

    def review(self, txt: Path, index: int | None = None) -> None:
        window = self._review
        if window is not None and window.winfo_exists():
            if window.path == txt:
                window.deiconify()
                window.focus_force()
                if index is not None:
                    window.select(index)
                return
            if not window.close():
                return
        try:
            doc = open_document(txt)
        except (DocumentError, OSError) as exc:
            self.actions.error(exc)
            return
        self._review = ReviewWindow(self, doc, index)

    def _save_review(self) -> None:
        if self._review is not None and self._review.winfo_exists():
            self._review.save()

    def speakers_dialog(self, txt: Path) -> None:
        SpeakersDialog(self, txt)

    # ── Задания ──────────────────────────────────────────────────────────────

    def watch(self, job_id: str) -> None:
        """Запомнить своё задание и сразу показать его."""
        self._own.add(job_id)
        self._running.add(job_id)
        self.watcher.poke()

    def _poll(self) -> None:
        self.watcher.visible = self.state() == "normal" or self.state() == "zoomed"
        snapshot = self.watcher.latest()
        if snapshot is not None:
            self.apply_snapshot(snapshot)
        self._poll_id = self.after(POLL_MS, self._poll)

    def apply_snapshot(self, snapshot: Snapshot) -> None:
        self.snapshot = snapshot
        for page in self.pages.values():
            if hasattr(page, "show"):
                page.show(snapshot)
        self.nav["run"].set_count(len(snapshot.active))
        text, tone = gpu_status(snapshot)
        self.gpu_lbl.configure(text=text, text_color=COLORS[tone])
        self._running |= {job["id"] for job in snapshot.active}
        for job in snapshot.finished:
            if job["id"] in self._running:
                self._running.discard(job["id"])
                self._ended(job)

    def _ended(self, job: dict[str, object]) -> None:
        if "library" in self.pages:
            self.pages["library"].refresh()
        if "models" in self.pages:
            self.pages["models"].shown()
        if job["id"] not in self._own or job["status"] == jobs.CANCELLED:
            return
        if should_notify(_seconds(job)):
            done = job["status"] == jobs.DONE
            kind = jobs.KIND_TITLES.get(str(job["kind"]), "")
            text = f"{kind}: {'готово' if done else 'ошибка'} — {job['title']}"
            notify_finished("audio2text", text, success=done)

    # ── Закрытие ─────────────────────────────────────────────────────────────

    def close(self) -> None:
        if self._review is not None and self._review.winfo_exists() and not self._review.close():
            return
        own = [job for job in self.snapshot.active if job["id"] in self._own]
        if own:
            answer = messagebox.askyesnocancel(
                "Расшифровка ещё идёт",
                "Продолжить её в фоне?\n\n"
                "Да — окно закроется, а текст появится сам.\n"
                "Нет — остановить, потом можно продолжить с того же места.",
                parent=self,
            )
            if answer is None:
                return
            if not answer:
                for job in own:
                    jobs.cancel(job["id"])
        self.destroy()

    def destroy(self) -> None:
        self.options.save()
        self.watcher.stop()
        if self._poll_id:
            try:
                self.after_cancel(self._poll_id)
            except tk.TclError:
                pass
        super().destroy()


def main() -> None:
    TranscribeApp().mainloop()


if __name__ == "__main__":
    main()
