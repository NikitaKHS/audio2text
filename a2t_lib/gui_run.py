"""Страница «Расшифровка»: записи, настройки запуска и ход заданий."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from tkinter import filedialog
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from a2t_lib import jobs
from a2t_lib.batch import ordered_files
from a2t_lib.gui_actions import plural, size_text
from a2t_lib.gui_jobs import Result, Snapshot, job_line, results
from a2t_lib.gui_state import FAST, QUALITY, RUSSIAN, SPEAKER_CHOICES
from a2t_lib.gui_widgets import (
    COLORS,
    DropZone,
    FieldCombo,
    FileRow,
    IconButton,
    LinkButton,
    ListRow,
    Page,
    PrimaryButton,
    SecondaryButton,
    Segmented,
    Text,
    entry,
    separator,
    shorten,
)
from a2t_lib.models import CUSTOM_PROFILE, find_profile, missing_models, model_title
from a2t_lib.telegram_bot import MODES
from a2t_lib.transcript_io import AUDIO_EXTENSIONS

if TYPE_CHECKING:
    from transcribe_gui import TranscribeApp

MODE_NOTES = {
    QUALITY: "Whisper large-v3",
    FAST: "Whisper turbo: быстро, но с ошибками",
}
LANGUAGES = {
    "auto": "Определить автоматически",
    "en": "Английский",
    "ru": "Русский",
    "de": "Немецкий",
    "fr": "Французский",
    "es": "Испанский",
    "it": "Итальянский",
    "pt": "Португальский",
    "pl": "Польский",
    "tr": "Турецкий",
    "uk": "Украинский",
    "kk": "Казахский",
    "zh": "Китайский",
    "ja": "Японский",
}
FILES_SHOWN = 8
FAILED_SHOWN = 4
SUMMARIES_SHOWN = 3
JOBS_WIDTH = 340
FILE_ICONS = {jobs.DONE: "✓", jobs.RUNNING: "▶", jobs.ERROR: "✗", jobs.CANCELLED: "–"}


def when_text(stamp: str, today: date | None = None) -> str:
    """«сегодня 14:05», «вчера 09:10» или «12.12 09:10»."""
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return ""
    days = ((today or date.today()) - moment.date()).days
    day = {0: "сегодня", 1: "вчера"}.get(days, f"{moment:%d.%m}")
    return f"{day} {moment:%H:%M}"


class JobRow(ctk.CTkFrame):
    """Идущее, ждущее или сорвавшееся задание."""

    def __init__(self, master, app: TranscribeApp, job: dict[str, Any]) -> None:
        super().__init__(master, fg_color="transparent")
        self.job_id = job["id"]
        self._origin = jobs.ORIGIN_TITLES.get(job.get("origin", ""), "")
        actions = app.actions
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x")
        # Кнопки занимают место раньше названия: длинное имя их не вытеснит.
        self.stop_btn = LinkButton(
            head, text="Остановить", command=lambda: actions.stop(self.job_id)
        )
        self.forget_btn = IconButton(
            head, "close", "×", width=28, height=28, command=lambda: actions.forget(self.job_id)
        )
        self.resume_btn = SecondaryButton(
            head,
            text="Продолжить",
            width=0,
            height=28,
            command=lambda: actions.resume(self.job_id),
        )
        self.name = Text(head, shorten(job["title"], 28), "body_bold")
        self.name.pack(side="left")
        self.bar = ctk.CTkProgressBar(
            self,
            height=6,
            corner_radius=3,
            fg_color=COLORS["elevated"],
            progress_color=COLORS["accent"],
        )
        self.line = Text(self, "", "caption", "text_secondary", wrap=True)
        self.line.pack(fill="x", pady=(4, 0))
        self.files = Text(self, "", "caption", "text_secondary", wrap=True)
        self._shown: tuple[Any, ...] = ()
        self.show(job)

    def show(self, job: dict[str, Any]) -> None:
        """Обновляет строку; перерисовка только при изменениях."""
        active = job["status"] in jobs.ACTIVE
        failed = job["status"] in (jobs.ERROR, jobs.INTERRUPTED)
        line = job_line(job)
        if failed and job.get("error"):
            line = str(job["error"])
        elif job["status"] == jobs.RUNNING:
            line = f"{float(job.get('progress') or 0):.0%} · {line}"
        if self._origin:
            line = f"{line} · {self._origin}"
        files = job.get("files") or []
        listing = ""
        if len(files) > 1:
            rows = [f"{FILE_ICONS.get(f['status'], '·')} {Path(f['audio']).name}" for f in files]
            more = [f"… и ещё {len(rows) - FILES_SHOWN}"] if len(rows) > FILES_SHOWN else []
            listing = "\n".join([*rows[:FILES_SHOWN], *more])
        progress = float(job.get("progress") or 0)
        shown = (active, failed, line, listing, round(progress, 3))
        if shown == self._shown:
            return
        before, self._shown = self._shown, shown
        self.line.configure(
            text=line, text_color=COLORS["danger_text" if failed else "text_secondary"]
        )
        self.bar.set(progress)
        if not before or before[0] != active:
            if active:
                self.resume_btn.pack_forget()
                self.forget_btn.pack_forget()
                self.stop_btn.pack(side="right", before=self.name)
                self.bar.pack(fill="x", pady=(6, 0), before=self.line)
            else:
                self.stop_btn.pack_forget()
                self.bar.pack_forget()
                self.forget_btn.pack(side="right", before=self.name)
                self.resume_btn.pack(side="right", padx=(0, 4), before=self.name)
        self.files.configure(text=listing)
        if listing and not self.files.winfo_manager():
            self.files.pack(fill="x", pady=(6, 0))


class RunPage(Page):
    def __init__(self, master, app: TranscribeApp) -> None:
        super().__init__(master, scroll=False)
        self.body.pack_configure(padx=0, pady=0)
        self.app = app
        self.options = app.options
        self.selected: list[Path] = []
        self.rows: dict[str, JobRow] = {}
        self._done_key: list[Any] = []
        self._names_shown = -1
        self.body.grid_columnconfigure(0, weight=1)
        self.body.grid_columnconfigure(1, minsize=JOBS_WIDTH)
        self.body.grid_rowconfigure(0, weight=1)
        self._build_form()
        self._build_jobs()
        self._traces = [
            (var, var.trace_add("write", lambda *_: self._refresh()))
            for var in (
                self.options.mode,
                self.options.speakers,
                self.options.profile,
                self.options.checkpoint,
                *self.options.voters,
                self.options.verify,
                self.options.primary,
                self.options.output_dir,
            )
        ]
        self._refresh()

    # ── Форма ────────────────────────────────────────────────────────────────

    def _build_form(self) -> None:
        left = ctk.CTkFrame(self.body, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(32, 7), pady=(24, 24))
        self.start_btn = PrimaryButton(left, command=self.start)
        # Справа — место, которое наверху занимает полоса прокрутки.
        self.start_btn.pack(side="bottom", fill="x", padx=(0, 17), pady=(12, 0))

        form = ctk.CTkScrollableFrame(
            left,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=COLORS["bg"],
            scrollbar_button_hover_color=COLORS["border"],
        )
        form.pack(side="top", fill="both", expand=True)
        self.drop = DropZone(form, self.pick_files)
        self.drop.pack(fill="x")
        self.files_box = ctk.CTkFrame(form, fg_color="transparent", height=0)
        self.files_box.pack(fill="x", pady=(8, 0))

        Text(form, "Что в записи", "body_bold").pack(anchor="w", pady=(20, 6))
        self.modes = Segmented(form, MODES, self.options.mode)
        self.modes.pack(anchor="w")
        self.models_row = ctk.CTkFrame(form, fg_color="transparent")
        self.models_row.pack(fill="x", pady=(4, 0))
        self.models_btn = LinkButton(
            self.models_row, text="Изменить", command=lambda: self.app.show_page("settings")
        )
        self.models_btn.pack(side="right", anchor="n")
        self.models_text = Text(self.models_row, "", "caption", "text_muted", wrap=True, margin=90)
        self.models_text.pack(side="left", fill="x", expand=True)
        self.language = FieldCombo(form, "Язык записи", self.options.language, LANGUAGES)

        self.voices = ctk.CTkFrame(form, fg_color="transparent")
        self.voices.pack(fill="x", pady=(24, 0))
        Text(self.voices, "Сколько человек говорит", "body_bold").pack(anchor="w", pady=(0, 6))
        Segmented(self.voices, SPEAKER_CHOICES, self.options.speakers).pack(anchor="w")
        self.voices_hint = Text(self.voices, "", "caption", "text_muted", wrap=True)
        self.voices_hint.pack(fill="x", pady=(6, 0))
        self.names_box = ctk.CTkFrame(self.voices, fg_color="transparent", height=0)
        self.names_box.pack(fill="x")

        Text(form, "Куда сохранить", "body_bold").pack(anchor="w", pady=(24, 0))
        place = ctk.CTkFrame(form, fg_color="transparent")
        place.pack(fill="x")
        self.place_text = Text(place, "", "body", "text_secondary")
        self.place_text.pack(side="left")
        LinkButton(place, text="Другая папка", command=self._pick_folder).pack(
            side="left", padx=(8, 0)
        )
        self.place_reset = LinkButton(
            place, text="Рядом с записью", command=lambda: self.options.output_dir.set("")
        )

    def _refresh(self) -> None:
        """Приводит форму в соответствие с выбором."""
        mode = self.options.mode.get()
        if mode == RUSSIAN:
            self.language.pack_forget()
            self.models_btn.pack(side="right", anchor="n", before=self.models_text)
            self.models_text.configure(text=self._models_line())
        else:
            self.models_btn.pack_forget()
            self.models_text.configure(text=MODE_NOTES[mode])
            self.language.pack(fill="x", pady=(8, 0), before=self.voices)
        choice = self.options.speakers.get()
        self.voices_hint.configure(
            text={
                "off": "Текст будет сплошным, без ролей.",
                "auto": "Точное число надёжнее: похожие голоса программа может принять за один.",
            }.get(choice, "Имена или роли — в порядке, в котором люди начинают говорить.")
        )
        folder = self.options.output_dir.get().strip()
        self.place_text.configure(text=shorten(folder, 44) if folder else "Рядом с записью")
        if folder:
            self.place_reset.pack(side="left")
        else:
            self.place_reset.pack_forget()
        self._show_names()
        self._show_files()

    def _models_line(self) -> str:
        options = self.options
        if options.profile.get() == CUSTOM_PROFILE:
            title, names = "Свой набор", [options.primary.get(), options.verify.get()]
            names += options.voter_names()
        else:
            profile = find_profile(options.profile.get())
            assert profile is not None
            title, names = profile.title, list(profile.models)
        if options.checkpoint.get().strip():
            names[0] = options.checkpoint.get().strip()
        size = sum(model.size_mb for model in missing_models(names))
        line = f"{title}: {', '.join(model_title(name) for name in names)}"
        return f"{line}. Докачается {size_text(size)}" if size else line

    def _show_names(self) -> None:
        count = self.options.visible_names()
        if count == self._names_shown:
            return
        self._names_shown = count
        for child in self.names_box.winfo_children():
            child.destroy()
        self.names_box.configure(height=1)
        self.names_box.grid_columnconfigure((0, 1, 2), weight=1, uniform="names")
        for i in range(count):
            entry(self.names_box, self.options.names[i], f"Имя или роль {i + 1}").grid(
                row=i // 3, column=i % 3, sticky="ew", padx=(0, 6), pady=(8, 0)
            )

    # ── Файлы ────────────────────────────────────────────────────────────────

    def add_files(self, paths: Sequence[Path]) -> None:
        self.selected = ordered_files([*self.selected, *paths])
        self._show_files()

    def remove_file(self, path: Path) -> None:
        self.selected = [item for item in self.selected if item != path]
        self._show_files()

    def pick_files(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in AUDIO_EXTENSIONS)
        paths = filedialog.askopenfilenames(
            parent=self.app,
            title="Записи для расшифровки",
            filetypes=[("Аудио и видео", patterns), ("Все файлы", "*.*")],
        )
        if paths:
            self.add_files([Path(path) for path in paths])

    def _pick_folder(self) -> None:
        folder = filedialog.askdirectory(parent=self.app, title="Папка для расшифровок")
        if folder:
            self.options.output_dir.set(str(Path(folder)))

    def _show_files(self) -> None:
        for child in self.files_box.winfo_children():
            child.destroy()
        self.files_box.configure(height=1)
        self.drop.set_compact(bool(self.selected))
        for path in self.selected:
            try:
                details = size_text(max(0.1, path.stat().st_size / 1e6))
            except OSError:
                details = "файл не найден"
            FileRow(self.files_box, path, details, self.remove_file).pack(fill="x")
        count = len(self.selected)
        ready = bool(count) and all(path.is_file() for path in self.selected)
        self.start_btn.set_ready(ready)
        self.start_btn.configure(
            text=f"Расшифровать {plural(count, 'запись', 'записи', 'записей')}"
            if count > 1
            else "Расшифровать"
        )

    def start(self) -> None:
        if not self.selected or not all(path.is_file() for path in self.selected):
            return
        if self.app.actions.transcribe(self.selected):
            self.selected = []
            self._show_files()

    # ── Задания ──────────────────────────────────────────────────────────────

    def _build_jobs(self) -> None:
        panel = ctk.CTkFrame(self.body, fg_color=COLORS["surface"], corner_radius=0)
        panel.grid(row=0, column=1, sticky="nsew")
        self.panel = ctk.CTkScrollableFrame(
            panel,
            width=JOBS_WIDTH - 40,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=COLORS["surface"],
            scrollbar_button_hover_color=COLORS["border"],
        )
        self.panel.pack(fill="both", expand=True, padx=(16, 0), pady=(18, 12))
        self.jobs_title = Text(self.panel, "Сейчас", "h2")
        self.jobs_box = ctk.CTkFrame(self.panel, fg_color="transparent", height=0)
        self.done_title = Text(self.panel, "Готово", "h2")
        self.done_box = ctk.CTkFrame(self.panel, fg_color="transparent", height=0)
        self.empty = Text(
            self.panel,
            "Здесь появятся ход расшифровки и готовые тексты, в том числе запущенные "
            "командами.\n\nОкно можно закрыть, работа продолжится.",
            "label",
            "text_muted",
            wrap=True,
            margin=20,
        )
        for widget in (self.jobs_title, self.jobs_box, self.done_title, self.done_box):
            widget.pack(fill="x")
        self.empty.pack(fill="x", padx=10)
        self.show(Snapshot([]))

    def show(self, snapshot: Snapshot) -> None:
        """Новый снимок заданий: меняются только строки, в которых что-то изменилось."""
        broken = [job for job in snapshot.finished if job["status"] != jobs.DONE]
        shown = [*snapshot.active, *broken[:FAILED_SHOWN]]
        if [job["id"] for job in shown] != list(self.rows):
            for child in self.jobs_box.winfo_children():
                child.destroy()
            self.rows = {}
            for number, job in enumerate(shown):
                if number:
                    separator(self.jobs_box).pack(fill="x", padx=(10, 12), pady=(0, 12))
                row = self.rows[job["id"]] = JobRow(self.jobs_box, self.app, job)
                row.pack(fill="x", padx=(10, 12), pady=(0, 14))
        else:
            for job in shown:
                self.rows[job["id"]].show(job)
        done = results(snapshot.jobs)
        summaries = [job for job in snapshot.finished if job.get("summary")][:SUMMARIES_SHOWN]
        self._show_done(done, summaries)
        self._show_section(self.jobs_title, self.jobs_box, bool(shown))
        self._show_section(self.done_title, self.done_box, bool(done or summaries))
        if shown or done or summaries:
            self.empty.pack_forget()
        elif not self.empty.winfo_manager():
            self.empty.pack(fill="x", padx=10)

    @staticmethod
    def _show_section(title: ctk.CTkLabel, box: ctk.CTkFrame, visible: bool) -> None:
        if visible and not title.winfo_manager():
            # Порядок в столбце постоянный: заголовок всегда прямо над своим списком.
            title.pack(fill="x", padx=10, pady=(6, 6), before=box)
        elif not visible and title.winfo_manager():
            title.pack_forget()
            box.configure(height=1)

    def _show_done(self, done: Sequence[Result], summaries: Sequence[dict[str, Any]]) -> None:
        key = [*[(r.txt, r.finished) for r in done], *[job["id"] for job in summaries]]
        if key == self._done_key:
            return
        self._done_key = key
        for child in self.done_box.winfo_children():
            child.destroy()
        actions = self.app.actions
        for job in summaries:
            path = Path(str(job["summary"]))
            ListRow(
                self.done_box,
                f"Резюме: {shorten(str(job['title']), 18)}",
                when_text(str(job.get("finished", ""))),
                lambda path=path: actions.open(path),
                menu=lambda path=path: [
                    ("Открыть", lambda: actions.open(path)),
                    ("Показать в папке", lambda: actions.reveal(path)),
                ],
            ).pack(fill="x")
        for result in done:
            ListRow(
                self.done_box,
                shorten(result.audio.stem, 26),
                when_text(result.finished),
                lambda txt=result.txt: self.app.review(txt),
                menu=lambda txt=result.txt: actions.menu(txt),
            ).pack(fill="x")

    def destroy(self) -> None:
        for var, trace in self._traces:
            var.trace_remove("write", trace)
        super().destroy()
