"""Страница «Готовые»: все расшифровки папки, поиск по ним, переход к нужной реплике."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from a2t_lib.diarize import format_clock
from a2t_lib.document import DocumentError, find_audio, find_transcripts, open_document
from a2t_lib.gui_actions import plural
from a2t_lib.gui_state import library_folder
from a2t_lib.gui_widgets import (
    IconButton,
    Page,
    PrimaryButton,
    SecondaryButton,
    Table,
    Text,
    entry,
    popup_menu,
)

if TYPE_CHECKING:
    from transcribe_gui import TranscribeApp

HITS_SHOWN = 300
SEARCH_PAUSE_MS = 200


def plain(text: str) -> str:
    """Для поиска регистр и «ё» не важны."""
    return text.casefold().replace("ё", "е")


@dataclass(frozen=True)
class Row:
    """Расшифровка в списке и её реплики, подготовленные к поиску."""

    path: Path
    title: str
    folder: str
    recorded: float
    length: float
    speakers: str
    flagged: int
    replies: tuple[tuple[float, str, str, str], ...]  # время, кто, текст, текст для поиска

    @property
    def cells(self) -> tuple[str, ...]:
        return (
            self.title,
            self.folder,
            f"{datetime.fromtimestamp(self.recorded):%d.%m.%Y}",
            format_clock(self.length),
            self.speakers,
            str(self.flagged or ""),
        )


# Столбец таблицы → по какому полю сортировать.
SORT_KEYS: dict[str, Any] = {
    "title": lambda row: plain(row.title),
    "folder": lambda row: (plain(row.folder), plain(row.title)),
    "date": lambda row: row.recorded,
    "length": lambda row: row.length,
    "speakers": lambda row: plain(row.speakers),
    "flagged": lambda row: row.flagged,
}


def read_row(path: Path, root: Path) -> Row | None:
    try:
        doc = open_document(path)
        audio = find_audio(doc)
        recorded = (audio or path).stat().st_mtime
    except (DocumentError, OSError):
        return None
    folder = path.parent.relative_to(root)
    names = dict.fromkeys(entry.speaker for entry in doc.entries if entry.speaker)
    return Row(
        path=path,
        title=doc.files.stem,
        folder="" if folder == Path(".") else str(folder),
        recorded=recorded,
        length=doc.end_of(len(doc.entries) - 1),
        speakers=", ".join(names),
        flagged=len(doc.transcript.flagged),
        replies=tuple((e.start, e.speaker, e.text, plain(e.text)) for e in doc.entries),
    )


class Scanner:
    """Читает расшифровки в отдельном потоке; неизменившиеся файлы берёт из памяти."""

    def __init__(self) -> None:
        self.results: queue.Queue[tuple[Path, list[Row]]] = queue.Queue()
        self._cache: dict[Path, tuple[tuple[int, int], Row | None]] = {}
        self._guard = threading.Lock()

    def scan(self, root: Path) -> None:
        threading.Thread(target=self._work, args=(root,), daemon=True).start()

    def _work(self, root: Path) -> None:
        with self._guard:
            rows = []
            for path in find_transcripts(root):
                try:
                    info = path.stat()
                except OSError:
                    continue
                mark = (info.st_mtime_ns, info.st_size)
                known = self._cache.get(path)
                if known is None or known[0] != mark:
                    known = (mark, read_row(path, root))
                    self._cache[path] = known
                if known[1]:
                    rows.append(known[1])
        self.results.put((root, rows))


class LibraryPage(Page):
    def __init__(self, master, app: TranscribeApp) -> None:
        self.root = library_folder(app.options)
        self.place = tk.StringVar(master, value=str(self.root))
        super().__init__(master, "Готовые", self.place, scroll=False)
        self.app = app
        self.options = app.options
        self.rows: list[Row] = []
        self.query = tk.StringVar(self)
        self._sort = ("date", True)
        self._hits: list[tuple[Row, int]] = []
        self._scanner = Scanner()
        self._pending: str | None = None
        self._poll_id: str | None = None

        SecondaryButton(self.head, text="Другая папка", width=0, command=self._pick).pack(
            side="right", anchor="n"
        )
        line = ctk.CTkFrame(self.body, fg_color="transparent")
        line.pack(fill="x", pady=(0, 10))
        self.count = Text(line, "", "caption", "text_muted")
        self.count.pack(side="right", padx=(12, 0))
        entry(line, self.query, "Найти слово или фразу во всех расшифровках").pack(
            side="left", fill="x", expand=True
        )
        self.query.trace_add("write", lambda *_: self._search_soon())

        self.actions_row = ctk.CTkFrame(self.body, fg_color="transparent")
        self.actions_row.pack(side="bottom", fill="x", pady=(12, 0))
        self.review_btn = PrimaryButton(
            self.actions_row, text="Проверить и исправить", height=38, command=self.open_selected
        )
        self.review_btn.pack(side="left")
        self.word_btn = SecondaryButton(
            self.actions_row, text="Word", width=70, height=38, command=self._word
        )
        self.word_btn.pack(side="left", padx=8)
        self.more_btn = IconButton(
            self.actions_row, "more", "…", width=38, height=38, command=self._menu
        )
        self.more_btn.pack(side="left")

        self.table = Table(
            self.body,
            [
                ("title", "Запись", 0),
                ("folder", "Папка", 170),
                ("date", "Дата", 100),
                ("length", "Длина", 80),
                ("speakers", "Кто говорит", 220),
                ("flagged", "Спорных", 80),
            ],
        )
        for key in SORT_KEYS:
            self.table.tree.heading(key, command=lambda key=key: self._sort_by(key))
        self.hits = Table(
            self.body,
            [
                ("time", "Время", 80),
                ("who", "Кто", 130),
                ("text", "Реплика", 0),
                ("record", "Запись", 190),
            ],
        )
        for table in (self.table, self.hits):
            table.tree.bind("<<TreeviewSelect>>", lambda _event: self._refresh_buttons())
            table.tree.bind("<Double-1>", self._on_double)
            table.tree.bind("<Return>", lambda _event: self.open_selected())
            table.tree.bind("<Button-3>", self._on_right_click)
        self.table.pack(fill="both", expand=True)
        self.nothing = Text(
            self.table,
            "В этой папке нет расшифровок.\nВыберите другую папку или расшифруйте первую запись.",
            "body",
            "text_muted",
            justify="center",
        )
        self._refresh_buttons()

    # ── Список ───────────────────────────────────────────────────────────────

    def shown(self) -> None:
        """Страницу открыли: список перечитывается в фоне."""
        self.refresh()

    def refresh(self) -> None:
        self._scanner.scan(self.root)
        if not self.rows:
            self.count.configure(text="Читаю…")
        if self._poll_id is None:
            self._poll()

    def _poll(self) -> None:
        self._poll_id = None
        try:
            root, rows = self._scanner.results.get_nowait()
        except queue.Empty:
            self._poll_id = self.after(100, self._poll)
            return
        if root == self.root and rows != self.rows:
            self.rows = rows
            self._fill()
        if self.rows:
            self.nothing.place_forget()
        else:
            self.nothing.place(relx=0.5, rely=0.45, anchor="center")
        self._search()

    def _fill(self) -> None:
        key, reverse = self._sort
        self.rows.sort(key=SORT_KEYS[key], reverse=reverse)
        tree = self.table.tree
        chosen = tree.selection()
        tree.delete(*tree.get_children())
        for row in self.rows:
            tree.insert("", "end", iid=str(row.path), values=row.cells)
        if chosen and tree.exists(chosen[0]):
            tree.selection_set(chosen[0])
        self._refresh_buttons()

    def _sort_by(self, key: str) -> None:
        current, reverse = self._sort
        # Даты и числа удобнее сразу от больших к меньшим.
        self._sort = (key, not reverse if key == current else key in ("date", "length", "flagged"))
        self._fill()

    def _pick(self) -> None:
        folder = filedialog.askdirectory(
            parent=self.app, title="Папка с расшифровками", initialdir=str(self.root)
        )
        if folder:
            self.root = Path(folder)
            self.place.set(str(self.root))
            self.options.library_dir.set(str(self.root))
            self.rows = []
            self._fill()
            self.refresh()

    # ── Поиск ────────────────────────────────────────────────────────────────

    def _search_soon(self) -> None:
        if self._pending:
            self.after_cancel(self._pending)
        self._pending = self.after(SEARCH_PAUSE_MS, self._search)

    def _search(self) -> None:
        if self._pending:
            self.after_cancel(self._pending)
            self._pending = None
        query = plain(" ".join(self.query.get().split()))
        if len(query) < 2:
            self.hits.pack_forget()
            if not self.table.winfo_manager():
                self.table.pack(fill="both", expand=True)
            self.count.configure(
                text=plural(len(self.rows), "расшифровка", "расшифровки", "расшифровок")
                if self.rows
                else ""
            )
            self._refresh_buttons()
            return
        found = [
            (row, index)
            for row in self.rows
            for index, reply in enumerate(row.replies)
            if query in reply[3]
        ]
        self._hits = found[:HITS_SHOWN]
        tree = self.hits.tree
        tree.delete(*tree.get_children())
        for number, (row, index) in enumerate(self._hits):
            start, who, text, _ = row.replies[index]
            tree.insert(
                "", "end", iid=str(number), values=(format_clock(start), who, text, row.title)
            )
        self.table.pack_forget()
        if not self.hits.winfo_manager():
            self.hits.pack(fill="both", expand=True)
        total = plural(len(found), "реплика", "реплики", "реплик") if found else "Не найдено"
        self.count.configure(
            text=f"{total}, показаны первые {HITS_SHOWN}" if len(found) > HITS_SHOWN else total
        )
        self._refresh_buttons()

    # ── Выбранное ────────────────────────────────────────────────────────────

    def selected(self) -> tuple[Path, int | None] | None:
        """Выбранная расшифровка; при поиске — ещё и номер реплики."""
        if self.hits.winfo_manager():
            chosen = self.hits.tree.selection()
            if not chosen:
                return None
            row, index = self._hits[int(chosen[0])]
            return row.path, index
        chosen = self.table.tree.selection()
        return (Path(chosen[0]), None) if chosen else None

    def _refresh_buttons(self) -> None:
        ready = self.selected() is not None
        self.review_btn.set_ready(ready)
        for button in (self.word_btn, self.more_btn):
            button.configure(state="normal" if ready else "disabled")

    def _on_double(self, event: tk.Event) -> None:
        if event.widget.identify_region(event.x, event.y) == "cell":
            self.open_selected()

    def _on_right_click(self, event: tk.Event) -> None:
        row = event.widget.identify_row(event.y)
        if row:
            event.widget.selection_set(row)
            self._menu()

    def open_selected(self) -> None:
        if chosen := self.selected():
            self.app.review(*chosen)

    def _word(self) -> None:
        if chosen := self.selected():
            self.app.actions.word(chosen[0])

    def _menu(self) -> None:
        if chosen := self.selected():
            popup_menu(self, self.app.actions.menu(chosen[0]))

    def destroy(self) -> None:
        for pending in (self._poll_id, self._pending):
            if pending:
                self.after_cancel(pending)
        super().destroy()
