"""Страница «Настройки»: наборы моделей, голоса, словарь, Whisper, резюме, Telegram-бот."""

from __future__ import annotations

from pathlib import Path
from tkinter import StringVar, filedialog
from typing import TYPE_CHECKING

import customtkinter as ctk

from a2t_lib.arbiter import DEFAULT_ARBITER_MODEL
from a2t_lib.bot_panel import BotPanel
from a2t_lib.config import COMPUTE_TYPES, DEVICES, MODELS
from a2t_lib.diarize import ENGINES
from a2t_lib.gui_widgets import (
    APPEARANCE,
    Collapsible,
    FieldCombo,
    FieldEntry,
    LinkButton,
    Page,
    PathRow,
    RadioList,
    SecondaryButton,
    Segmented,
    Text,
    TextArea,
    ToggleRow,
)
from a2t_lib.models import (
    CUSTOM_PROFILE,
    PRIMARY,
    PROFILES,
    VERIFY,
    VOTER,
    model_title,
    models_for,
)
from a2t_lib.summary import CONTEXT_SIZES, SUMMARY_MODELS, ensure_template_file

if TYPE_CHECKING:
    from transcribe_gui import TranscribeApp

PRESET_TITLES = {
    "safe": "Надёжный",
    "balanced": "Баланс",
    "max_quality": "Максимум",
    "fast": "Быстро",
}
# Языковые модели для сверки по смыслу; можно вписать любую с Hugging Face.
ARBITER_MODELS = [DEFAULT_ARBITER_MODEL, "Qwen/Qwen3-4B-Instruct-2507"]
WHISPER_SWITCHES = {
    "postprocess": ("Убирать зацикленные повторы", "Whisper иногда повторяет фразу на тишине"),
    "vad_filter": ("Пропускать тишину", "Выключите, если пропадает тихая речь"),
    "condition_on_previous_text": ("Учитывать предыдущий текст", "Связнее, но чаще зацикливается"),
    "save_plain": ("Текст без времени", ""),
    "save_srt": ("Субтитры .srt", ""),
    "save_raw": ("Необработанный текст", ""),
    "save_review": ("Список сомнительных мест", ""),
    "resume": ("Продолжать после остановки", "С места, на котором расшифровка прервалась"),
}


class SettingsPage(Page):
    def __init__(self, master, app: TranscribeApp) -> None:
        super().__init__(master, "Настройки", "Действуют и на задания, запущенные командами")
        self.app = app
        self.options = app.options
        self._common(self.section("Общее"))
        self._russian(self.section("Русская речь", "Какие модели слушают запись."))
        self._voices(self.section("Голоса", "Чем делить запись по говорящим."))
        self._dictionary(
            self.section(
                "Словарь замен",
                "Имена, города и термины, которые модели пишут по-своему.",
            )
        )
        self._whisper(self.section("Любой язык", "Модель Whisper."))
        self._summary(
            self.section(
                "Резюме",
                "Черновик составляет языковая модель в программе Ollama, без интернета.",
            )
        )
        self.bot = BotPanel(
            self.section(
                "Telegram-бот",
                "Пришлите боту запись с телефона, и компьютер ответит текстом. Работает, пока "
                "открыто это окно.",
            ),
            app.options,
        )
        self.bot.pack(fill="x")

    def _pick_file(self, variable: StringVar, title: str, kind: str, pattern: str) -> None:
        path = filedialog.askopenfilename(
            parent=self.app, title=title, filetypes=[(kind, pattern), ("Все файлы", "*.*")]
        )
        if path:
            variable.set(str(Path(path)))

    # ── Разделы ──────────────────────────────────────────────────────────────

    def _common(self, body: ctk.CTkFrame) -> None:
        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x")
        Text(row, "Оформление", "body").pack(side="left")
        Segmented(row, APPEARANCE, self.options.appearance, command=ctk.set_appearance_mode).pack(
            side="right"
        )
        ToggleRow(
            body,
            "Уступать видеокарту играм",
            "Задание подождёт, пока видеокарта занята другой программой",
            self.options.wait_gpu,
        ).pack(fill="x", pady=(14, 0))
        ToggleRow(
            body,
            "Время реплик в Word",
            "Ставить [00:12:34] перед каждой репликой",
            self.options.docx_timestamps,
        ).pack(fill="x", pady=(14, 0))

    def _russian(self, body: ctk.CTkFrame) -> None:
        RadioList(
            body,
            [(profile.id, profile.title, profile.note) for profile in PROFILES],
            self.options.profile,
            command=self.options.choose_profile,
        ).pack(fill="x")
        ToggleRow(
            body,
            "Сверять спорные места по смыслу",
            "Языковая модель выбирает вариант там, где модели так и не сошлись. Нужно 9 ГБ "
            "на диске, расшифровка дольше",
            self.options.llm_check,
        ).pack(fill="x", pady=(8, 0))
        Collapsible(body, "Свой набор моделей и исправления", self._own_models).pack(
            fill="x", pady=(10, 0)
        )

    def _own_models(self, body: ctk.CTkFrame) -> None:
        changed = lambda _value: self.options.models_changed()  # noqa: E731
        for label, variable, role in (
            ("Основная модель", self.options.primary, PRIMARY),
            ("Проверяет", self.options.verify, VERIFY),
            ("Третий голос", self.options.voters[0], VOTER),
            ("Четвёртый голос", self.options.voters[1], VOTER),
        ):
            choices = {model.id: model.title for model in models_for(role)}
            if role == VOTER:
                choices = {"": "Не нужен", **choices}
            FieldCombo(body, label, variable, choices, command=changed).pack(fill="x", pady=(0, 10))
        self.own_note = Text(body, "", "caption", "text_muted", wrap=True)
        self.own_note.pack(fill="x", pady=(0, 10))
        PathRow(
            body,
            "Своя дообученная модель вместо основной",
            self.options.checkpoint,
            "Файл .ckpt, если есть",
            lambda: self._pick_file(
                self.options.checkpoint, "Дообученная модель GigaAM", "Модель GigaAM", "*.ckpt"
            ),
        ).pack(fill="x", pady=(0, 10))
        FieldCombo(
            body,
            "Языковая модель для сверки по смыслу",
            self.options.llm_model,
            ARBITER_MODELS,
            readonly=False,
        ).pack(fill="x", pady=(0, 10))
        PathRow(
            body,
            "Подтверждённые исправления",
            self.options.corrections,
            "JSON с точечными правками, если есть",
            lambda: self._pick_file(self.options.corrections, "Исправления", "JSON", "*.json"),
        ).pack(fill="x")
        self.options.profile.trace_add("write", lambda *_: self._show_own())
        self._show_own()

    def _show_own(self) -> None:
        if not self.own_note.winfo_exists():
            return
        custom = self.options.profile.get() == CUSTOM_PROFILE
        self.own_note.configure(
            text=f"Свой набор, основная — {model_title(self.options.primary.get())}."
            if custom
            else "Это один из готовых наборов. Измените любую модель, и получится свой."
        )

    def _voices(self, body: ctk.CTkFrame) -> None:
        FieldCombo(body, "", self.options.diarizer, {"auto": "Автоматически", **ENGINES}).pack(
            fill="x"
        )

    def _dictionary(self, body: ctk.CTkFrame) -> None:
        PathRow(
            body,
            "",
            self.options.dictionary,
            'JSON вида {"неправильно": "правильно"}',
            lambda: self._pick_file(self.options.dictionary, "Словарь замен", "JSON", "*.json"),
        ).pack(fill="x")
        LinkButton(body, text="Открыть словарь", command=self._open_dictionary).pack(
            anchor="w", pady=(6, 0)
        )

    def _open_dictionary(self) -> None:
        path = self.options.dictionary.get().strip()
        if path:
            self.app.actions.open(Path(path))

    def _whisper(self, body: ctk.CTkFrame) -> None:
        Segmented(
            body, PRESET_TITLES, self.options.preset, command=self.options.choose_preset
        ).pack(anchor="w", pady=(0, 12))
        Text(body, "Подсказка: о чём запись, как пишутся имена", "caption", "text_secondary").pack(
            anchor="w", pady=(0, 3)
        )
        TextArea(body, self.options.prompt).pack(fill="x", pady=(0, 10))
        Text(body, "Важные слова через запятую", "caption", "text_secondary").pack(
            anchor="w", pady=(0, 3)
        )
        TextArea(body, self.options.hotwords, height=44).pack(fill="x")
        Collapsible(body, "Тонкая настройка", self._whisper_details).pack(fill="x", pady=(10, 0))

    def _whisper_details(self, body: ctk.CTkFrame) -> None:
        values = self.options.whisper
        grid = ctk.CTkFrame(body, fg_color="transparent")
        grid.pack(fill="x")
        grid.grid_columnconfigure((0, 1), weight=1, uniform="whisper")
        fields = [
            FieldCombo(grid, "Модель", values["model"], MODELS, readonly=False),
            FieldCombo(grid, "Точность вычислений", values["compute_type"], COMPUTE_TYPES),
            FieldCombo(grid, "Устройство", values["device"], DEVICES),
            FieldEntry(grid, "Номер видеокарты", values["device_index"]),
            FieldEntry(grid, "Ширина поиска (beam size)", values["beam_size"]),
            FieldEntry(grid, "Число попыток (best of)", values["best_of"]),
            FieldEntry(grid, "Порог тишины (no speech)", values["no_speech_threshold"]),
        ]
        for i, field in enumerate(fields):
            field.grid(
                row=i // 2,
                column=i % 2,
                sticky="ew",
                padx=(0, 8) if i % 2 == 0 else (8, 0),
                pady=(0, 10),
            )
        for name, (title, note) in WHISPER_SWITCHES.items():
            ToggleRow(body, title, note, values[name]).pack(fill="x", pady=(6, 0))

    def _summary(self, body: ctk.CTkFrame) -> None:
        FieldCombo(body, "Модель", self.options.summary_model, SUMMARY_MODELS, readonly=False).pack(
            fill="x"
        )
        FieldCombo(
            body,
            "Сколько текста читает за раз, токенов",
            self.options.summary_ctx,
            [str(size) for size in CONTEXT_SIZES],
        ).pack(fill="x", pady=(10, 10))
        SecondaryButton(body, text="Изменить шаблон", width=0, command=self._open_template).pack(
            anchor="w"
        )

    def _open_template(self) -> None:
        try:
            self.app.actions.open(ensure_template_file())
        except OSError as exc:
            self.app.actions.error(f"Не удалось создать шаблон:\n{exc}")
