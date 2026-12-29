"""Окно проверки: реплики, звук с нужного места, варианты других моделей, роли.

Текст и копии прежних версий — document.py, те же, что у команд: если другая программа правит
эту же расшифровку, окно подхватит его правки, а при споре спросит, чья версия нужна.
"""

from __future__ import annotations

import bisect
import queue
import threading
import tkinter as tk
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from a2t_lib import document
from a2t_lib.diarize import format_clock
from a2t_lib.document import Document, DocumentError
from a2t_lib.gui_dialogs import RolesDialog
from a2t_lib.gui_widgets import (
    COLORS,
    FONTS,
    RADIUS,
    LinkButton,
    PrimaryButton,
    SecondaryButton,
    Table,
    Text,
    set_window_icon,
)
from a2t_lib.hypotheses import Variant, take_variant
from a2t_lib.player import AudioPlayer, load_samples, playback_available
from a2t_lib.transcript_io import AUDIO_EXTENSIONS, Entry, clean_text

TICK_MS = 150
# Раз в столько тиков проверяется, не изменил ли файл кто-то ещё.
FILE_CHECK_TICKS = 12
VARIANTS_PAUSE_MS = 350
VARIANTS_SHOWN = 5
SPEAKER_KEYS = 9
CONTEXT_ROWS = 4
HELP = (
    "Щелчок по реплике — слушать с неё · Пробел — пауза, в поле текста Ctrl+Пробел · "
    "Ctrl+1, 2, 3 — чья реплика · F3 — следующая спорная · Ctrl+S — сохранить"
)


class ReviewWindow(ctk.CTkToplevel):
    def __init__(self, master, doc: Document, index: int | None = None) -> None:
        super().__init__(master)
        self.doc = doc
        self._original: list[str] = []
        self._starts: list[float] = []
        self._disputed: set[int] = set()
        self._current: int | None = None
        self._played_from: int | None = None
        self._playing_row: int | None = None
        self._dirty = False
        self._player: AudioPlayer | None = None
        self._audio_queue: queue.Queue = queue.Queue()
        self._after_id: str | None = None
        self._variants_after: str | None = None
        self._ticks = 0
        self._seen_change = 0

        self.geometry("1180x800")
        self.minsize(860, 560)
        self.configure(fg_color=COLORS["bg"])
        set_window_icon(self)
        self._build()
        self.load(doc)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._bind_keys()
        self.after(150, self.focus_force)
        self._load_audio(document.find_audio(doc))
        if index is not None:
            self.select(index)
        self._tick()

    @property
    def path(self) -> Path:
        return self.doc.path

    @property
    def entries(self) -> list[Entry]:
        return self.doc.entries

    # ── Вид ──────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=20, pady=(16, 10))
        self.save_btn = PrimaryButton(
            top, text="Сохранить", width=130, height=38, command=self.save
        )
        self.save_btn.pack(side="right")
        self.next_btn = SecondaryButton(
            top, text="Следующая спорная", width=0, height=38, command=self.next_disputed
        )
        self.next_btn.pack(side="right", padx=8)
        self.play_btn = SecondaryButton(
            top, text="Слушать", width=100, height=38, command=self._toggle, state="disabled"
        )
        self.play_btn.pack(side="right")
        info = ctk.CTkFrame(top, fg_color="transparent")
        info.pack(side="left", fill="x", expand=True)
        self.name_lbl = Text(info, "", "title")
        self.name_lbl.pack(anchor="w")
        self.summary_var = tk.StringVar(self)
        Text(info, self.summary_var, "caption", "text_muted").pack(anchor="w")

        # Строка о звуке видна, только пока он загружается или если с ним что-то не так.
        self.sound = ctk.CTkFrame(self, fg_color="transparent")
        self.audio_var = tk.StringVar(self)
        Text(self.sound, self.audio_var, "label", "text_secondary").pack(side="left")
        self.pick_btn = LinkButton(self.sound, text="Указать запись", command=self._pick_audio)

        Text(self, HELP, "caption", "text_muted").pack(
            side="bottom", anchor="w", padx=20, pady=(0, 12)
        )
        self._build_editor()
        self.table = Table(
            self,
            [("n", "№", 56), ("time", "Время", 84), ("speaker", "Кто", 140), ("text", "Текст", 0)],
        )
        self.table.pack(fill="both", expand=True, padx=20)
        self.table.tag("disputed", background="warning_soft")
        self.table.tag("edited", foreground="success")
        self.table.tag("deleted", foreground="text_muted")
        self.table.tag("playing", background="accent_soft")
        tree = self.table.tree
        tree.bind("<<TreeviewSelect>>", self._on_select)
        tree.bind("<ButtonRelease-1>", self._on_click)
        tree.bind("<Return>", lambda _event: self._play_current() or "break")

    def _build_editor(self) -> None:
        panel = ctk.CTkFrame(self, fg_color="transparent")
        panel.pack(side="bottom", fill="x", padx=20, pady=(12, 8))
        panel.grid_columnconfigure(0, weight=3)
        panel.grid_columnconfigure(1, weight=2, minsize=320)
        left = ctk.CTkFrame(panel, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        head = ctk.CTkFrame(left, fg_color="transparent")
        head.pack(fill="x", pady=(0, 6))
        self.where = Text(head, "Выберите реплику в списке", "caption", "text_muted")
        self.where.pack(side="left")
        self.join_btn = LinkButton(head, text="Склеить с предыдущей", command=self.join_previous)
        self.join_btn.pack(side="right")
        self.split_btn = LinkButton(head, text="Разрезать по курсору", command=self.split_at_cursor)
        self.split_btn.pack(side="right")
        self.editor = ctk.CTkTextbox(
            left,
            height=124,
            font=FONTS["body"],
            fg_color=COLORS["input"],
            text_color=COLORS["text"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=RADIUS["sm"],
            wrap="word",
            undo=True,
        )
        self.editor.pack(fill="both", expand=True)
        self.editor.bind("<KeyRelease>", lambda _event: self._commit())
        self.editor.bind("<FocusOut>", lambda _event: self._commit())

        right = ctk.CTkFrame(panel, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        self.roles_box = ctk.CTkFrame(right, fg_color="transparent", height=1)
        self.roles_box.pack(fill="x", pady=(0, 8))
        self.variants_title = Text(right, "", "caption", "text_muted", wrap=True)
        self.variants_title.pack(fill="x")
        self.variants_box = ctk.CTkFrame(right, fg_color="transparent", height=1)
        self.variants_box.pack(fill="both", expand=True)

    def _bind_keys(self) -> None:
        def on(keys: Sequence[str], action: Callable[[], object]) -> None:
            for key in keys:
                self.bind(key, lambda _event: action() or "break")

        self.bind("<space>", self._on_space)
        on(["<Control-space>"], self._toggle)
        on(["<Control-s>", "<Control-S>"], self.save)
        on(["<F3>"], self.next_disputed)
        # В русской раскладке Tk не узнаёт Ctrl+S по букве: ловим по коду клавиши.
        self.bind("<Control-KeyPress>", self._on_control)
        for number in range(1, SPEAKER_KEYS + 1):
            on([f"<Control-Key-{number}>"], lambda number=number: self._speaker_by_key(number))

    def _on_control(self, event: tk.Event) -> str | None:
        if event.keycode == 83 and event.keysym.lower() != "s":
            self.save()
            return "break"
        return None

    # ── Документ ─────────────────────────────────────────────────────────────

    def load(self, doc: Document) -> None:
        """Показывает документ; место в списке сохраняется по времени."""
        place = self.entries[self._current].start if self._current is not None else None
        self.doc = doc
        self._current = None
        self._original = [item.text for item in doc.entries]
        self.name_lbl.configure(text=doc.files.stem)
        self._fill()
        self._set_dirty(False)
        self._remember_file()
        self.table.tree["displaycolumns"] = (
            "#all" if doc.transcript.with_speakers else ("n", "time", "text")
        )
        if place is not None:
            self.select(max(0, bisect.bisect_right(self._starts, place) - 1))
        else:
            self._show_entry()

    def _fill(self) -> None:
        """Перестраивает список: после загрузки, разрезания или склейки."""
        self._starts = [item.start for item in self.entries]
        self._disputed = set(self.doc.transcript.flagged)
        for index in range(len(self.entries)):
            if any(v.backing >= 2 for v in document.variants_of(self.doc, index)):
                self._disputed.add(index)
        tree = self.table.tree
        tree.delete(*tree.get_children())
        for index in range(len(self.entries)):
            tree.insert(
                "", "end", iid=str(index), values=self._cells(index), tags=self._tags(index)
            )
        self._show_summary()

    def _show_summary(self) -> None:
        count = len(self._disputed)
        disputed = f" · спорных {count}, со знаком «?»" if count else ""
        self.summary_var.set(f"Реплик {len(self.entries)}{disputed}")
        self.next_btn.configure(state="normal" if count else "disabled")

    def _cells(self, index: int) -> tuple[str, ...]:
        item = self.entries[index]
        text = clean_text(item.text) or "(будет удалена при сохранении)"
        mark = " ?" if index in self._disputed else ""
        return f"{index + 1}{mark}", format_clock(item.start), item.speaker, text

    def _tags(self, index: int) -> tuple[str, ...]:
        tags = ["disputed"] if index in self._disputed else []
        text = clean_text(self.entries[index].text)
        if not text:
            tags.append("deleted")
        elif text != clean_text(self._original[index]):
            tags.append("edited")
        if index == self._playing_row:
            tags = [tag for tag in tags if tag != "disputed"] + ["playing"]
        return tuple(tags)

    def _refresh_row(self, index: int) -> None:
        if self.table.tree.exists(str(index)):
            self.table.tree.item(str(index), values=self._cells(index), tags=self._tags(index))

    def select(self, index: int) -> None:
        name = str(min(max(0, index), len(self.entries) - 1))
        tree = self.table.tree
        tree.selection_set(name)
        tree.focus(name)
        if not tree.bbox(name):
            # Несколько строк сверху оставляем: видно, о чём говорили перед этой репликой.
            tree.yview_moveto(max(0, int(name) - CONTEXT_ROWS) / len(self.entries))
        self._on_select()

    def _on_select(self, _event: tk.Event | None = None) -> None:
        chosen = self.table.tree.selection()
        if not chosen or int(chosen[0]) == self._current:
            return
        self._commit()
        self._current = int(chosen[0])
        self._show_entry()

    def _show_entry(self) -> None:
        index = self._current
        ready = index is not None
        for button in (self.split_btn, self.join_btn):
            button.configure(state="normal" if ready else "disabled")
        self.editor.delete("1.0", "end")
        if index is None:
            self.where.configure(text="Выберите реплику в списке")
        else:
            item = self.entries[index]
            end = format_clock(self.doc.end_of(index))
            self.where.configure(text=f"Реплика {index + 1}, {format_clock(item.start)} – {end}")
            self.editor.insert("1.0", item.text)
        self.editor.edit_reset()
        self._show_roles()
        self._show_variants()

    def _commit(self) -> None:
        """Текст из поля — в реплику."""
        if self._current is None:
            return
        item = self.entries[self._current]
        text = self.editor.get("1.0", "end-1c")
        if text == item.text:
            return
        item.text = text
        self._set_dirty(True)
        self._refresh_row(self._current)
        if self._variants_after:
            self.after_cancel(self._variants_after)
        self._variants_after = self.after(VARIANTS_PAUSE_MS, self._show_variants)

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = dirty
        self.title(f"{'• ' if dirty else ''}Проверка: {self.doc.files.stem}")
        self.save_btn.set_ready(dirty)

    # ── Роли ─────────────────────────────────────────────────────────────────

    def speakers(self) -> list[str]:
        return list(dict.fromkeys(item.speaker for item in self.entries if item.speaker))

    def _show_roles(self) -> None:
        for child in self.roles_box.winfo_children():
            child.destroy()
        self.roles_box.configure(height=1)
        if self._current is None or not self.doc.transcript.with_speakers:
            return
        mine = self.entries[self._current].speaker
        for name in self.speakers()[:6]:
            chosen = {"fg_color": COLORS["accent_soft"], "text_color": COLORS["accent_text"]}
            SecondaryButton(
                self.roles_box,
                text=name,
                width=0,
                height=30,
                command=lambda name=name: self.set_speaker(name),
                **(chosen if name == mine else {}),
            ).pack(side="left", padx=(0, 6))
        LinkButton(self.roles_box, text="Переименовать", command=self._rename_roles).pack(
            side="left"
        )

    def set_speaker(self, name: str) -> None:
        if self._current is None or self.entries[self._current].speaker == name:
            return
        self.entries[self._current].speaker = name
        self._set_dirty(True)
        self._refresh_row(self._current)
        self._show_roles()

    def _speaker_by_key(self, number: int) -> None:
        names = self.speakers()
        if number <= len(names):
            self.set_speaker(names[number - 1])

    def _rename_roles(self) -> None:
        RolesDialog(self, self.speakers(), self.rename)

    def rename(self, names: dict[str, str]) -> None:
        """Новые имена ролей во всей расшифровке."""
        changed = False
        for item in self.entries:
            new = clean_text(names.get(item.speaker, "")).replace(":", "")
            if new and new != item.speaker:
                item.speaker = new[:40]
                changed = True
        if changed:
            self._set_dirty(True)
            for index in range(len(self.entries)):
                self._refresh_row(index)
            self._show_roles()

    # ── Варианты других моделей ──────────────────────────────────────────────

    def _show_variants(self) -> None:
        self._variants_after = None
        for child in self.variants_box.winfo_children():
            child.destroy()
        self.variants_box.configure(height=1)
        if self._current is None:
            self.variants_title.configure(text="")
            return
        if not self.doc.streams:
            self.variants_title.configure(
                text="Рядом нет данных моделей (.data.json): сравнить не с чем. Добавить их "
                "можно через «Второе мнение»."
            )
            return
        found = document.variants_of(self.doc, self._current)[:VARIANTS_SHOWN]
        self.variants_title.configure(
            text="Другие модели услышали иначе. Нажмите, чтобы подставить:"
            if found
            else "Другие модели услышали то же самое."
        )
        for variant in found:
            self._variant_row(variant)

    def _variant_row(self, variant: Variant) -> None:
        row = ctk.CTkFrame(self.variants_box, fg_color="transparent")
        row.pack(fill="x", pady=(6, 0))
        said = f"«{variant.said}»" if variant.said else "пропущено"
        Text(row, f"{said} →", "label", "text_secondary").pack(side="left", padx=(0, 6))
        votes = Counter(variant.heard.values())
        for heard, count in votes.most_common(3):
            times = f"  ×{count}" if count > 1 else ""
            SecondaryButton(
                row,
                text=f"{heard or 'убрать'}{times}",
                width=0,
                height=28,
                command=lambda heard=heard: self.take(variant, heard),
            ).pack(side="left", padx=(0, 6))

    def take(self, variant: Variant, heard: str) -> None:
        """Подставляет в реплику услышанное другой моделью."""
        if self._current is None:
            return
        text = take_variant(self.entries[self._current].text, variant, heard)
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", text)
        self._commit()

    # ── Разрезать и склеить ──────────────────────────────────────────────────

    def split_at_cursor(self) -> None:
        """Делит реплику по курсору: вторую часть можно отдать другому человеку."""
        if self._current is None:
            return
        self._commit()
        index, item = self._current, self.entries[self._current]
        head = self.editor.get("1.0", "insert")
        tail = item.text[len(head) :].lstrip()
        if not head.strip() or not tail:
            self.summary_var.set("Поставьте курсор перед словом, с которого говорит другой человек")
            return
        # Время считается по словам целой реплики, поэтому до того, как она укоротится.
        start = document.word_time(self.doc, index, len(item.text) - len(tail))
        second = Entry(start, item.end, tail, item.speaker)
        item.text = head.rstrip()
        if item.end is not None:
            item.end = start
        self.entries.insert(index + 1, second)
        self._original.insert(index + 1, "")
        self._shift_flags(index + 1, 1)
        self._rebuilt(index + 1)

    def join_previous(self) -> None:
        if not self._current:
            return
        self._commit()
        index = self._current
        item, before = self.entries[index], self.entries[index - 1]
        before.text = f"{before.text.rstrip()} {item.text.lstrip()}".strip()
        before.end = item.end
        del self.entries[index], self._original[index]
        self._shift_flags(index, -1)
        self._rebuilt(index - 1)

    def _shift_flags(self, start: int, step: int) -> None:
        removed = start if step < 0 else None
        self.doc.transcript.flagged = {
            flag + step if flag >= start else flag
            for flag in self.doc.transcript.flagged
            if flag != removed
        }

    def _rebuilt(self, index: int) -> None:
        self._current = None
        self._fill()
        self._set_dirty(True)
        self.select(index)

    def next_disputed(self) -> None:
        if not self._disputed:
            return
        places = sorted(self._disputed)
        start = -1 if self._current is None else self._current
        self.select(next((i for i in places if i > start), places[0]))
        self._play_current()

    # ── Звук ─────────────────────────────────────────────────────────────────

    def _sound_note(self, text: str, *, pick: bool = False) -> None:
        self.audio_var.set(text)
        self.pick_btn.pack_forget()
        if pick:
            self.pick_btn.pack(side="left", padx=8)
        if text:
            self.sound.pack(fill="x", padx=20, pady=(0, 8), before=self.table)
        else:
            self.sound.pack_forget()

    def _load_audio(self, path: Path | None) -> None:
        if not playback_available():
            self._sound_note("Звук недоступен: запустите setup.bat ещё раз")
            return
        if path is None:
            self._sound_note("Запись не нашлась рядом с текстом.", pick=True)
            return
        self._sound_note(f"Загружаю звук: {path.name}…")
        self.play_btn.configure(state="disabled")

        def work() -> None:
            try:
                self._audio_queue.put((path, load_samples(str(path)), None))
            except Exception as exc:  # повреждённый файл, нет кодека, нехватка памяти
                self._audio_queue.put((path, None, exc))

        threading.Thread(target=work, daemon=True).start()

    def _pick_audio(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in AUDIO_EXTENSIONS)
        path = filedialog.askopenfilename(
            parent=self,
            title="Исходная запись",
            initialdir=str(self.path.parent),
            filetypes=[("Аудио и видео", patterns), ("Все файлы", "*.*")],
        )
        if path:
            self._load_audio(Path(path))

    def _on_click(self, event: tk.Event) -> None:
        if self.table.tree.identify_region(event.x, event.y) == "cell":
            self._play_current()

    def _toggle(self) -> None:
        if not self._player:
            return
        if not self._player.playing and self._current not in (None, self._played_from):
            # Выбрали другую реплику стрелками: играем с неё, иначе продолжаем с паузы.
            self._play_current()
            return
        try:
            self._player.toggle()
        except Exception as exc:
            self._audio_error(exc)

    def _play_current(self) -> None:
        if not self._player or self._current is None:
            return
        self._played_from = self._current
        try:
            self._player.play(self.entries[self._current].start)
        except Exception as exc:
            self._audio_error(exc)

    def _audio_error(self, exc: Exception) -> None:
        if self._player:
            self._player.close()
        self._sound_note(f"Ошибка звука: {exc}")

    def _on_space(self, event: tk.Event) -> str | None:
        if event.widget is self.editor._textbox:
            return None  # в поле текста пробел — это пробел
        self._toggle()
        return "break"

    def _tick(self) -> None:
        while not self._audio_queue.empty():
            _path, samples, problem = self._audio_queue.get()
            if problem:
                # Текст ошибки у декодера длинный, с полным путём: кнопку он бы вытеснил.
                self._sound_note(f"Не удалось открыть звук ({type(problem).__name__}).", pick=True)
                continue
            if self._player:
                self._player.close()
            self._player = AudioPlayer(samples)
            self.play_btn.configure(state="normal")
            self._sound_note("")
        playing = bool(self._player and self._player.playing)
        self.play_btn.configure(text="Пауза" if playing else "Слушать")
        row = None
        if playing and self._player and self._starts:
            row = max(0, bisect.bisect_right(self._starts, self._player.position()) - 1)
        if row != self._playing_row:
            before, self._playing_row = self._playing_row, row
            for index in (before, row):
                if index is not None:
                    self._refresh_row(index)
            if row is not None and self.focus_get() is not self.editor._textbox:
                self.table.tree.see(str(row))
        self._ticks += 1
        if self._ticks % FILE_CHECK_TICKS == 0:
            self._check_file()
        self._after_id = self.after(TICK_MS, self._tick)

    # ── Файл на диске ────────────────────────────────────────────────────────

    def _remember_file(self) -> None:
        try:
            self._seen_change = self.path.stat().st_mtime_ns
        except OSError:
            self._seen_change = 0

    def _check_file(self) -> None:
        """Подхватывает чужие правки, если в окне нет своих несохранённых."""
        try:
            changed = self.path.stat().st_mtime_ns
        except OSError:
            return
        if changed == self._seen_change:
            return
        self._seen_change = changed
        try:
            doc = document.open_document(self.path)
        except (DocumentError, OSError):
            return
        if doc.revision == self.doc.revision:
            return
        if self._dirty:
            self.summary_var.set(
                "Этот текст сейчас изменил кто-то ещё. При сохранении спрошу, чья версия нужна"
            )
        else:
            self.load(doc)
            self.summary_var.set(f"{self.summary_var.get()} · загружены свежие правки")

    def save(self) -> bool:
        self._commit()
        if not self._dirty:
            return True
        try:
            document.save(self.doc, self.doc.transcript)
        except DocumentError:
            if not self._resolve_conflict():
                return False
        except OSError as exc:
            messagebox.showerror("Сохранение", f"Не удалось сохранить:\n{exc}", parent=self)
            return False
        self.load(document.open_document(self.path))
        self.summary_var.set(f"{self.summary_var.get()} · сохранено")
        return True

    def _resolve_conflict(self) -> bool:
        """Файл изменили мимо окна. True — на диске то, что нужно показать."""
        mine = messagebox.askyesnocancel(
            "Текст изменился",
            "Пока вы правили, эту расшифровку изменила другая программа.\n\n"
            "Да — сохранить вашу версию, чужая останется в папке .history.\n"
            "Нет — показать чужую, ваши правки пропадут.",
            parent=self,
        )
        if mine is None:
            return False
        if mine:
            self.doc.revision = document.open_document(self.path).revision
            document.save(self.doc, self.doc.transcript)
        return True

    def close(self) -> bool:
        """False — пользователь передумал закрывать."""
        self._commit()
        if self._dirty:
            answer = messagebox.askyesnocancel(
                "Проверка", "Сохранить исправления перед закрытием?", parent=self
            )
            if answer is None or (answer and not self.save()):
                return False
        self.destroy()
        return True

    def destroy(self) -> None:
        for pending in (self._after_id, self._variants_after):
            if pending:
                try:
                    self.after_cancel(pending)
                except tk.TclError:
                    pass
        if self._player:
            self._player.close()
        super().destroy()
