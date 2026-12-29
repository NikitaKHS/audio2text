"""Оформление и виджеты окна. Цвета — пары (светлая тема, тёмная тема)."""

from __future__ import annotations

import sys
import tkinter as tk
from collections.abc import Callable, Sequence
from pathlib import Path
from tkinter import ttk

import customtkinter as ctk
from customtkinter.windows.widgets import ctk_scrollbar

# ── Оформление ───────────────────────────────────────────────────────────────

Color = tuple[str, str]

# Серые слегка зеленоваты: они из одного семейства с акцентом.
COLORS: dict[str, Color] = {
    "bg": ("#fdfefe", "#151918"),
    "sidebar": ("#eef2f1", "#101413"),
    "surface": ("#f3f6f5", "#1c2120"),
    "surface_hover": ("#e9eeed", "#252c2a"),
    "elevated": ("#e4eae9", "#2a3230"),
    "border": ("#d5dddb", "#323b39"),
    "border_active": ("#1f7a70", "#48b0a3"),
    "text": ("#18201f", "#e8edec"),
    "text_secondary": ("#42504d", "#b5c0be"),
    "text_muted": ("#5b6966", "#8f9c99"),
    "accent": ("#1f7a70", "#237c72"),
    "accent_hover": ("#18645b", "#1d6c63"),
    "accent_text": ("#17665d", "#74d2c6"),
    "accent_soft": ("#dceeea", "#19352f"),
    "accent_track": ("#a9d6cf", "#1c4d46"),
    "warning": ("#7d5200", "#e6b655"),
    "warning_soft": ("#fbefd6", "#362b13"),
    "success": ("#1b7442", "#56c78f"),
    "danger": ("#b0342b", "#c94f46"),
    "danger_text": ("#a52f27", "#f09189"),
    "input": ("#ffffff", "#111514"),
}
ON_ACCENT = "#ffffff"

# Внутренний радиус меньше внешнего: поле и кнопка внутри блока, строка внутри списка.
RADIUS = {"sm": 6, "md": 8, "lg": 12}

_FAMILY = "Segoe UI"
_FAMILY_BOLD = "Segoe UI Semibold"
# Пять размеров и два начертания на всё окно.
FONTS = {
    "title": (_FAMILY_BOLD, 20),
    "h2": (_FAMILY_BOLD, 15),
    "body": (_FAMILY, 14),
    "body_bold": (_FAMILY_BOLD, 14),
    "label": (_FAMILY, 13),
    "caption": (_FAMILY, 12),
    "mono": ("Cascadia Mono", 12),
    "button_lg": (_FAMILY_BOLD, 15),
    "button": (_FAMILY_BOLD, 13),
}

# Высота одной строки: у CTk она всегда 28, и пояснение отрывается от своего названия.
LINE_HEIGHTS = {"title": 28, "h2": 22, "body": 20, "body_bold": 20, "label": 19, "caption": 18}

# Значки из системного шрифта Windows 10 и 11; на других системах — пусто.
ICON_FONT = "Segoe MDL2 Assets"
ICONS = {
    "mic": "\ue720",
    "library": "\ue8f1",
    "models": "\ue896",
    "commands": "\ue756",
    "settings": "\ue713",
    "add": "\ue710",
    "close": "\ue711",
    "done": "\ue73e",
    "folder": "\ue838",
    "search": "\ue721",
    "more": "\ue712",
    "file": "\ue8a5",
    "copy": "\ue8c8",
}

# На экране 1080p без увеличения мелковато.
SCALE = 1.1
# Левая часть раздела: название и пояснение.
SECTION_WIDTH = 232
# В широком окне строки не растягиваются: иначе переключатель далеко от своей подписи.
PAGE_WIDTH = 960

APPEARANCE = {"system": "Как в Windows", "light": "Светлая", "dark": "Тёмная"}


def apply_theme(appearance: str = "system") -> None:
    ctk.set_appearance_mode(appearance if appearance in APPEARANCE else "system")
    ctk.set_default_color_theme("green")
    ctk.set_widget_scaling(SCALE)
    ctk.set_window_scaling(1.0)


def shade(name: str) -> str:
    """Один цвет для виджетов без поддержки двух тем (ttk, меню)."""
    return COLORS[name][1 if ctk.get_appearance_mode() == "Dark" else 0]


def icon_text(name: str) -> str:
    return ICONS[name] if sys.platform == "win32" else ""


def _bind_tree(widget: tk.Misc, event: str, callback: Callable[[tk.Event], None]) -> None:
    """CTk-виджет состоит из вложенных частей: событие нужно на каждой."""
    widget.bind(event, callback, add="+")
    for child in widget.winfo_children():
        _bind_tree(child, event, callback)


def clickable(widget: tk.Misc, callback: Callable[[], None]) -> None:
    def cursor(part: tk.Misc) -> None:
        try:
            part.configure(cursor="hand2")
        except (tk.TclError, TypeError, ValueError):
            pass
        for child in part.winfo_children():
            cursor(child)

    _bind_tree(widget, "<Button-1>", lambda _event: callback())
    cursor(widget)


# Коды клавиш Windows: в русской раскладке Tk не узнаёт Ctrl+V по букве.
_EDIT_KEYS = {
    65: "<<SelectAll>>",
    67: "<<Copy>>",
    86: "<<Paste>>",
    88: "<<Cut>>",
    89: "<<Redo>>",
    90: "<<Undo>>",
}


def enable_cyrillic_shortcuts(root: tk.Misc, extra: dict[int, Callable[[], object]]) -> None:
    """Сочетания с Ctrl в русской раскладке; extra — код клавиши → действие окна."""

    def handle(event: tk.Event) -> str | None:
        if event.keysym.isascii() and event.keysym != "??":
            return None  # латинская раскладка: сработает обычная привязка
        if event.keycode in extra:
            extra[event.keycode]()
            return "break"
        if event.keycode in _EDIT_KEYS:
            event.widget.event_generate(_EDIT_KEYS[event.keycode])
            return "break"
        return None

    root.bind_all("<Control-KeyPress>", handle, add="+")


class _ScrollbarCanvas(ctk_scrollbar.CTkCanvas):
    """Полоса прокрутки CTk при каждой перерисовке пересчитывает всю страницу, и та открывается
    секунды. Без этого она рисуется вместе с остальными, при ближайшем простое окна."""

    def update_idletasks(self) -> None:
        pass


ctk_scrollbar.CTkCanvas = _ScrollbarCanvas


def set_window_icon(window: tk.Tk | tk.Toplevel) -> None:
    path = Path(__file__).parent.parent / "assets" / "audio2text.ico"
    if sys.platform == "win32" and path.is_file():
        try:
            window.iconbitmap(str(path))
        except tk.TclError:
            pass


def _drop_trace(variable: tk.Variable, trace: str) -> None:
    try:
        variable.trace_remove("write", trace)
    except tk.TclError:
        pass


# ── Текст ────────────────────────────────────────────────────────────────────


class Text(ctk.CTkLabel):
    """Подпись. wrap=True — переносит строки по ширине родителя."""

    def __init__(
        self,
        master,
        value: str | tk.Variable = "",
        font: str = "body",
        tone: str = "text",
        *,
        wrap: bool = False,
        margin: int = 0,
        **kwargs,
    ) -> None:
        source = {"textvariable": value} if isinstance(value, tk.Variable) else {"text": value}
        height = LINE_HEIGHTS.get(font, 20)
        options = {"anchor": "w", "justify": "left", "height": height, **source, **kwargs}
        super().__init__(master, font=FONTS[font], text_color=COLORS[tone], **options)
        self._margin = margin
        if wrap:
            master.bind("<Configure>", self._fit, add="+")

    def _fit(self, event: tk.Event) -> None:
        if not self.winfo_exists():
            return
        width = int(event.width / self._get_widget_scaling()) - self._margin
        if width > 60 and abs(width - (self.cget("wraplength") or 0)) > 4:
            self.configure(wraplength=width)


def icon(master, name: str, size: int = 16, tone: str = "text_secondary", **kwargs):
    options = {"width": size + 8, **kwargs}
    return ctk.CTkLabel(
        master,
        text=icon_text(name),
        font=(ICON_FONT, size),
        text_color=COLORS[tone],
        **options,
    )


# ── Кнопки ───────────────────────────────────────────────────────────────────


class PrimaryButton(ctk.CTkButton):
    def __init__(self, master, **kwargs) -> None:
        defaults = {
            "height": 44,
            "corner_radius": RADIUS["md"],
            "fg_color": COLORS["accent"],
            "hover_color": COLORS["accent_hover"],
            "text_color": ON_ACCENT,
            "text_color_disabled": COLORS["text_muted"],
            "font": FONTS["button_lg"],
        }
        super().__init__(master, **{**defaults, **kwargs})

    def set_ready(self, ready: bool) -> None:
        self.configure(
            state="normal" if ready else "disabled",
            fg_color=COLORS["accent" if ready else "elevated"],
        )


def _padded(text: str) -> str:
    """Поля по бокам от подписи: у CTk они равны скруглению, и текст липнет к краям."""
    return f"\u2002{text}\u2002"


class SecondaryButton(ctk.CTkButton):
    def __init__(self, master, **kwargs) -> None:
        if not kwargs.get("width", 1):
            kwargs["text"] = _padded(kwargs["text"])
        defaults = {
            "height": 34,
            "corner_radius": RADIUS["sm"],
            "fg_color": COLORS["elevated"],
            "hover_color": COLORS["border"],
            "text_color": COLORS["text"],
            "text_color_disabled": COLORS["text_muted"],
            "font": FONTS["button"],
        }
        super().__init__(master, **{**defaults, **kwargs})


class LinkButton(ctk.CTkButton):
    def __init__(self, master, **kwargs) -> None:
        defaults = {
            "height": 28,
            "width": 0,
            "corner_radius": RADIUS["sm"],
            "fg_color": "transparent",
            "hover_color": COLORS["surface_hover"],
            "text_color": COLORS["accent_text"],
            "text_color_disabled": COLORS["text_muted"],
            "font": FONTS["label"],
        }
        super().__init__(master, **{**defaults, **kwargs})


class IconButton(ctk.CTkButton):
    """Кнопка-значок; без значков (не Windows) показывает запасной текст."""

    def __init__(self, master, name: str, fallback: str, **kwargs) -> None:
        glyph = icon_text(name)
        defaults = {
            "text": glyph or fallback,
            "font": (ICON_FONT, 13) if glyph else FONTS["button"],
            "width": 34,
            "height": 34,
            "corner_radius": RADIUS["sm"],
            "fg_color": "transparent",
            "hover_color": COLORS["surface_hover"],
            "text_color": COLORS["text_secondary"],
        }
        super().__init__(master, **{**defaults, **kwargs})


# ── Блоки страницы ───────────────────────────────────────────────────────────


def separator(master) -> ctk.CTkFrame:
    # Такую тонкую фигуру CTk не рисует, поэтому цвет линии задан и фону под ней.
    color = COLORS["elevated"]
    return ctk.CTkFrame(master, height=1, corner_radius=0, fg_color=color, bg_color=color)


class Page(ctk.CTkFrame):
    """Страница: тело self.body, обычно с прокруткой, и шапка, если есть заголовок."""

    def __init__(
        self, master, title: str = "", subtitle: str | tk.Variable = "", *, scroll: bool = True
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.head = ctk.CTkFrame(self, fg_color="transparent")
        if title:
            self.head.pack(fill="x", padx=32, pady=(24, 12))
            texts = ctk.CTkFrame(self.head, fg_color="transparent")
            texts.pack(side="left", fill="x", expand=True)
            Text(texts, title, "title").pack(anchor="w")
            if subtitle:
                Text(texts, subtitle, "label", "text_muted", wrap=True).pack(
                    anchor="w", fill="x", pady=(2, 0)
                )
        if scroll:
            self.body = ctk.CTkScrollableFrame(
                self,
                fg_color="transparent",
                corner_radius=0,
                scrollbar_button_color=COLORS["border"],
                scrollbar_button_hover_color=COLORS["text_muted"],
            )
            self.body.pack(fill="both", expand=True, padx=(32, 6), pady=(8, 10))
            self.column = ctk.CTkFrame(self.body, fg_color="transparent")
            self.column.pack(fill="x", padx=(0, 16))
            self.body.bind("<Configure>", self._fit_column, add="+")
        else:
            self.body = ctk.CTkFrame(self, fg_color="transparent")
            self.body.pack(fill="both", expand=True, padx=32, pady=(0, 24))
        self._margin = 16

    def _fit_column(self, event: tk.Event) -> None:
        margin = max(16, round(event.width / self._get_widget_scaling()) - PAGE_WIDTH)
        if margin != self._margin:
            self._margin = margin
            self.column.pack_configure(padx=(0, margin))

    def section(self, title: str, note: str = "") -> ctk.CTkFrame:
        """Раздел страницы: слева о чём он, справа содержимое. Возвращает правую часть."""
        if self.column.winfo_children():
            separator(self.column).pack(fill="x", pady=(8, 24))
        row = ctk.CTkFrame(self.column, fg_color="transparent")
        row.pack(fill="x", pady=(0, 16))
        row.grid_columnconfigure(0, minsize=SECTION_WIDTH)
        row.grid_columnconfigure(1, weight=1)
        about = ctk.CTkFrame(row, fg_color="transparent")
        about.grid(row=0, column=0, sticky="nw")
        Text(about, title, "h2").pack(anchor="w")
        if note:
            Text(about, note, "caption", "text_muted", wraplength=SECTION_WIDTH - 36).pack(
                anchor="w", pady=(4, 0)
            )
        body = ctk.CTkFrame(row, fg_color="transparent")
        body.grid(row=0, column=1, sticky="nsew")
        return body


class NavItem(ctk.CTkFrame):
    """Пункт бокового меню: значок, подпись и счётчик."""

    def __init__(self, master, name: str, title: str, command: Callable[[], None]) -> None:
        super().__init__(master, fg_color="transparent", corner_radius=RADIUS["md"])
        self._selected = False
        self.icon = icon(self, name, 15, width=30)
        self.icon.pack(side="left", padx=(10, 6), pady=7)
        self.label = Text(self, title, "body", "text_secondary")
        self.label.pack(side="left")
        self.badge = ctk.CTkLabel(
            self,
            text="",
            width=22,
            height=20,
            corner_radius=10,
            font=FONTS["caption"],
            fg_color=COLORS["accent"],
            text_color=ON_ACCENT,
        )
        clickable(self, command)
        _bind_tree(self, "<Enter>", lambda _event: self._paint(True))
        _bind_tree(self, "<Leave>", lambda _event: self._paint(False))

    def _paint(self, hover: bool) -> None:
        if not self._selected:
            self.configure(fg_color=COLORS["surface_hover"] if hover else "transparent")

    def select(self, yes: bool) -> None:
        self._selected = yes
        self.configure(fg_color=COLORS["elevated"] if yes else "transparent")
        self.icon.configure(text_color=COLORS["accent_text" if yes else "text_secondary"])
        self.label.configure(
            text_color=COLORS["text" if yes else "text_secondary"],
            font=FONTS["body_bold" if yes else "body"],
        )

    def set_count(self, count: int) -> None:
        if count:
            self.badge.configure(text=str(count))
            self.badge.pack(side="right", padx=(0, 10))
        else:
            self.badge.pack_forget()


class RadioList(ctk.CTkFrame):
    """Один вариант из нескольких: название и пояснение, нажимается вся строка."""

    def __init__(
        self,
        master,
        options: Sequence[tuple[str, str, str]],
        variable: tk.StringVar,
        command: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._variable = variable
        self._command = command
        self.buttons: dict[str, ctk.CTkRadioButton] = {}
        for value, title, note in options:
            row = ctk.CTkFrame(self, fg_color="transparent")
            row.pack(fill="x", pady=(0, 12))
            button = ctk.CTkRadioButton(
                row,
                text=title,
                variable=variable,
                value=value,
                command=lambda value=value: self._select(value),
                font=FONTS["body"],
                text_color=COLORS["text"],
                radiobutton_width=18,
                radiobutton_height=18,
                border_width_unchecked=2,
                border_width_checked=5,
                border_color=COLORS["text_muted"],
                fg_color=COLORS["accent"],
                hover_color=COLORS["accent_hover"],
            )
            button.pack(anchor="w")
            label = Text(row, note, "caption", "text_muted", wrap=True, margin=30)
            label.pack(fill="x", padx=(26, 0))
            clickable(label, lambda value=value: self._select(value))
            self.buttons[value] = button

    def _select(self, value: str) -> None:
        self._variable.set(value)
        if self._command:
            self._command(value)


class Segmented(ctk.CTkSegmentedButton):
    """Компактный выбор: на кнопках подписи, в переменной — идентификаторы."""

    def __init__(
        self,
        master,
        options: dict[str, str],
        variable: tk.StringVar,
        command: Callable[[str], None] | None = None,
        **kwargs,
    ) -> None:
        self._titles = {key: _padded(title) for key, title in options.items()}
        self._ids = {title: key for key, title in self._titles.items()}
        self._bound = variable
        self._on_change = command
        defaults = {
            "height": 34,
            "font": FONTS["label"],
            "corner_radius": RADIUS["sm"],
            "border_width": 2,
            "fg_color": COLORS["elevated"],
            "selected_color": COLORS["accent"],
            "selected_hover_color": COLORS["accent_hover"],
            "unselected_color": COLORS["elevated"],
            "unselected_hover_color": COLORS["border"],
            "text_color": COLORS["text"],
        }
        super().__init__(
            master,
            values=list(self._titles.values()),
            command=self._pick,
            **{**defaults, **kwargs},
        )
        self._bound_trace = variable.trace_add("write", lambda *_: self.refresh())
        self.refresh()

    def _pick(self, title: str) -> None:
        self._bound.set(self._ids[title])
        if self._on_change:
            self._on_change(self._ids[title])

    def refresh(self) -> None:
        title = self._titles.get(self._bound.get(), "")
        self.set(title)
        # Белая подпись нужна только выбранной кнопке: у остальных фон светлый.
        for value, button in self._buttons_dict.items():
            button.configure(text_color=ON_ACCENT if value == title else COLORS["text"])

    def destroy(self) -> None:
        _drop_trace(self._bound, self._bound_trace)
        super().destroy()


class ToggleRow(ctk.CTkFrame):
    """Переключатель с подписью. Переменная — BooleanVar или StringVar со значениями 1 и 0."""

    def __init__(
        self,
        master,
        title: str,
        subtitle: str,
        variable: tk.Variable,
        command: Callable[[], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        values = (True, False) if isinstance(variable, tk.BooleanVar) else ("1", "0")
        self._variable = variable
        # Дорожка тоньше кружка: белый кружок на светлом фоне не был бы виден.
        self.switch = ctk.CTkSwitch(
            self,
            text="",
            variable=variable,
            onvalue=values[0],
            offvalue=values[1],
            command=command,
            width=42,
            switch_width=40,
            switch_height=20,
            border_width=3,
            fg_color=COLORS["border"],
            progress_color=COLORS["accent_track"],
        )
        self.switch.pack(side="right", padx=(12, 0))
        self._trace = variable.trace_add("write", self._paint)
        self._paint()
        texts = ctk.CTkFrame(self, fg_color="transparent")
        texts.pack(side="left", fill="x", expand=True)
        Text(texts, title, "body").pack(anchor="w")
        if subtitle:
            Text(texts, subtitle, "caption", "text_muted", wrap=True).pack(anchor="w", fill="x")

    def _paint(self, *_args: str) -> None:
        on = self._variable.get() in (True, "1")
        color = COLORS["accent" if on else "text_muted"]
        self.switch.configure(button_color=color, button_hover_color=color)

    def destroy(self) -> None:
        _drop_trace(self._variable, self._trace)
        super().destroy()


def _field_label(master, label: str) -> None:
    if label:
        Text(master, label, "caption", "text_secondary").pack(anchor="w", pady=(0, 3))


class FieldCombo(ctk.CTkFrame):
    """Список значений с подписью. options — словарь «значение: подпись» или список."""

    def __init__(
        self,
        master,
        label: str,
        variable: tk.StringVar,
        options: dict[str, str] | Sequence[str],
        readonly: bool = True,
        command: Callable[[str], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        _field_label(self, label)
        self._titles = dict(options) if isinstance(options, dict) else {v: v for v in options}
        self._ids = {title: key for key, title in self._titles.items()}
        self._bound = variable
        self._command = command
        self.combo = ctk.CTkComboBox(
            self,
            values=list(self._titles.values()),
            command=self._pick,
            height=34,
            font=FONTS["body"],
            dropdown_font=FONTS["label"],
            corner_radius=RADIUS["sm"],
            border_width=1,
            fg_color=COLORS["input"],
            border_color=COLORS["border"],
            button_color=COLORS["elevated"],
            button_hover_color=COLORS["border"],
            dropdown_fg_color=COLORS["surface"],
            dropdown_hover_color=COLORS["elevated"],
            dropdown_text_color=COLORS["text"],
            text_color=COLORS["text"],
            state="readonly" if readonly else "normal",
        )
        self.combo.pack(fill="x")
        if not readonly:
            self.combo.bind("<KeyRelease>", lambda _event: self._type())
        self._trace = variable.trace_add("write", lambda *_: self.refresh())
        self.refresh()

    def _type(self) -> None:
        text = self.combo.get().strip()
        self._bound.set(self._ids.get(text, text))

    def _pick(self, title: str) -> None:
        value = self._ids.get(title, title)
        self._bound.set(value)
        if self._command:
            self._command(value)

    def refresh(self) -> None:
        title = self._titles.get(self._bound.get(), self._bound.get())
        if self.combo.get().strip() != title:
            self.combo.set(title)

    def destroy(self) -> None:
        _drop_trace(self._bound, self._trace)
        super().destroy()


def _show_focus(field: ctk.CTkEntry | ctk.CTkTextbox) -> None:
    """Рамка цвета акцента у поля, в которое сейчас печатают."""
    for event, color in (("<FocusIn>", "border_active"), ("<FocusOut>", "border")):
        field.bind(event, lambda _e, c=color: field.configure(border_color=COLORS[c]), add="+")


def entry(master, variable: tk.Variable, placeholder: str = "", **kwargs) -> ctk.CTkEntry:
    """Поле ввода. Подсказка видна и при связанной переменной, пока поле пустое."""
    defaults = {
        "height": 34,
        "font": FONTS["body"],
        "corner_radius": RADIUS["sm"],
        "border_width": 1,
        "fg_color": COLORS["input"],
        "border_color": COLORS["border"],
        "text_color": COLORS["text"],
    }
    field = ctk.CTkEntry(master, textvariable=variable, **{**defaults, **kwargs})
    _show_focus(field)
    if not placeholder:
        return field
    hint = ctk.CTkLabel(
        field,
        text=placeholder,
        font=FONTS["label"],
        text_color=COLORS["text_muted"],
        fg_color=COLORS["input"],
        height=20,
    )
    focused = [False]

    def show(*_args) -> None:
        if not field.winfo_exists():
            return
        if variable.get() or focused[0]:
            hint.place_forget()
        else:
            hint.place(x=9, rely=0.5, anchor="w")

    def focus(inside: bool) -> None:
        focused[0] = inside
        show()

    hint.bind("<Button-1>", lambda _event: field.focus_set())
    field.bind("<FocusIn>", lambda _event: focus(True), add="+")
    field.bind("<FocusOut>", lambda _event: focus(False), add="+")
    trace = variable.trace_add("write", show)
    field.bind("<Destroy>", lambda _event: _drop_trace(variable, trace))
    show()
    return field


class FieldEntry(ctk.CTkFrame):
    def __init__(
        self, master, label: str, variable: tk.Variable, placeholder: str = "", **kwargs
    ) -> None:
        super().__init__(master, fg_color="transparent")
        _field_label(self, label)
        entry(self, variable, placeholder, **kwargs).pack(fill="x")


class PathRow(ctk.CTkFrame):
    """Путь с кнопками «Выбрать» и «Очистить»."""

    def __init__(
        self,
        master,
        label: str,
        variable: tk.StringVar,
        placeholder: str,
        command: Callable[[], None],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        _field_label(self, label)
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x")
        SecondaryButton(row, text="Выбрать", width=90, command=command).pack(side="right")
        IconButton(row, "close", "×", command=lambda: variable.set("")).pack(side="right", padx=4)
        entry(row, variable, placeholder).pack(side="left", fill="x", expand=True)


class TextArea(ctk.CTkTextbox):
    """Многострочное поле, связанное с переменной."""

    def __init__(self, master, variable: tk.StringVar, height: int = 64, **kwargs) -> None:
        super().__init__(
            master,
            height=height,
            font=FONTS["body"],
            fg_color=COLORS["input"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=RADIUS["sm"],
            text_color=COLORS["text"],
            wrap="word",
            **kwargs,
        )
        self.insert("1.0", variable.get())
        self.bind("<KeyRelease>", lambda _event: variable.set(self.get("1.0", "end").strip()))
        _show_focus(self)


class Collapsible(ctk.CTkFrame):
    """Раздел, который раскрывается по нажатию. Содержимое строится при первом открытии."""

    def __init__(self, master, title: str, build: Callable[[ctk.CTkFrame], None]) -> None:
        super().__init__(master, fg_color="transparent")
        self._title = title
        self._build = build
        self._built = False
        self.is_open = False
        self.button = LinkButton(self, text=self._label(), anchor="w", command=self.toggle)
        self.button.pack(anchor="w")
        self.body = ctk.CTkFrame(self, fg_color="transparent")

    def _label(self) -> str:
        return f"{'▾' if self.is_open else '▸'}  {self._title}"

    def toggle(self) -> None:
        self.is_open = not self.is_open
        self.button.configure(text=self._label())
        if not self.is_open:
            self.body.pack_forget()
            return
        if not self._built:
            self._build(self.body)
            self._built = True
        self.body.pack(fill="x", pady=(8, 0))


class DropZone(ctk.CTkFrame):
    """Место, куда перетаскивают записи; по нажатию открывает выбор файлов."""

    def __init__(self, master, on_click: Callable[[], None]) -> None:
        super().__init__(
            master,
            fg_color=COLORS["surface"],
            corner_radius=RADIUS["lg"],
            border_width=2,
            border_color=COLORS["border"],
        )
        self._inner = ctk.CTkFrame(self, fg_color="transparent")
        self._inner.pack(fill="x", padx=20, pady=26)
        icon(self._inner, "add", 18, "accent_text", width=30).pack(side="left", padx=(0, 12))
        texts = ctk.CTkFrame(self._inner, fg_color="transparent")
        texts.pack(side="left")
        self.title_lbl = Text(texts, "", "h2")
        self.title_lbl.pack(anchor="w")
        self.note = Text(texts, "Аудио или видео, можно сразу несколько", "label", "text_muted")
        self.set_compact(False)
        clickable(self, on_click)
        _bind_tree(self, "<Enter>", lambda _event: self._hover(True))
        _bind_tree(self, "<Leave>", lambda _event: self._hover(False))

    def set_compact(self, compact: bool) -> None:
        """Когда записи уже выбраны, хватает одной строки."""
        self.title_lbl.configure(
            text="Добавить ещё" if compact else "Перетащите запись или нажмите",
            font=FONTS["body" if compact else "h2"],
        )
        self._inner.pack_configure(pady=6 if compact else 26)
        if compact:
            self.note.pack_forget()
        else:
            self.note.pack(anchor="w")

    def _hover(self, inside: bool) -> None:
        self.configure(border_color=COLORS["border_active" if inside else "border"])


def shorten(text: str, limit: int) -> str:
    """Длинное имя с многоточием посередине: начало и расширение остаются видны."""
    if len(text) <= limit:
        return text
    tail = max(8, limit // 3)
    return f"{text[: limit - tail - 1].rstrip()}…{text[-tail:].lstrip()}"


class ListRow(ctk.CTkFrame):
    """Строка списка: нажимается целиком, справа сведения и, если нужно, меню «…»."""

    def __init__(
        self,
        master,
        title: str,
        note: str,
        command: Callable[[], None],
        menu: Callable[[], Sequence[tuple[str, Callable[[], None]] | None]] | None = None,
    ) -> None:
        super().__init__(master, fg_color="transparent", corner_radius=RADIUS["md"])
        if menu:
            IconButton(
                self, "more", "…", width=30, height=30, command=lambda: popup_menu(self, menu())
            ).pack(side="right", padx=(0, 4), pady=4)
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(side="left", fill="x", expand=True, padx=(10, 6), pady=4)
        Text(body, note, "caption", "text_muted").pack(side="right", padx=(8, 0))
        Text(body, title, "body", "accent_text").pack(side="left")
        clickable(body, command)
        _bind_tree(self, "<Enter>", lambda _event: self.configure(fg_color=COLORS["surface_hover"]))
        _bind_tree(self, "<Leave>", lambda _event: self.configure(fg_color="transparent"))


class FileRow(ctk.CTkFrame):
    """Выбранная запись: имя, размер и кнопка «убрать»."""

    def __init__(self, master, path: Path, details: str, on_remove: Callable[[Path], None]) -> None:
        super().__init__(master, fg_color="transparent")
        remove = IconButton(
            self, "close", "×", width=28, height=28, command=lambda: on_remove(path)
        )
        remove.pack(side="right", padx=(4, 0))
        self.details = Text(self, details, "caption", "text_muted")
        self.details.pack(side="right", padx=(8, 4))
        Text(self, shorten(path.name, 60), "body").pack(
            side="left", fill="x", expand=True, padx=(4, 0), pady=2
        )


# ── Таблицы и меню ───────────────────────────────────────────────────────────


class Table(ctk.CTkFrame):
    """Таблица на ttk.Treeview: тысячи строк без задержек, в отличие от виджетов CTk.

    columns — (ключ, заголовок, ширина); столбец с шириной 0 занимает всё свободное место.
    """

    def __init__(self, master, columns: Sequence[tuple[str, str, int]], **kwargs) -> None:
        defaults = {
            "fg_color": COLORS["input"],
            "corner_radius": RADIUS["lg"],
            "border_width": 1,
            "border_color": COLORS["border"],
        }
        super().__init__(master, **{**defaults, **kwargs})
        self._style_name = f"T{id(self)}.Treeview"
        self._tags: dict[str, dict[str, str]] = {}
        self._scale = self._get_widget_scaling()
        self._style()
        self.tree = ttk.Treeview(
            self,
            columns=[key for key, _, _ in columns],
            show="headings",
            style=self._style_name,
            selectmode="browse",
        )
        for key, title, width in columns:
            pixels = round((width or 120) * self._scale)
            self.tree.heading(key, text=title, anchor="w")
            self.tree.column(
                key, width=pixels, minwidth=min(pixels, 80), stretch=not width, anchor="w"
            )
        self._scroll = ctk.CTkScrollbar(
            self,
            command=self.tree.yview,
            fg_color="transparent",
            button_color=COLORS["border"],
            button_hover_color=COLORS["text_muted"],
        )
        self.tree.configure(yscrollcommand=self._scrolled)
        self.tree.pack(side="left", fill="both", expand=True, padx=8, pady=8)

    def _scrolled(self, first: str, last: str) -> None:
        """Полоса видна, только когда строки не помещаются."""
        needed = float(first) > 0 or float(last) < 1
        if needed and not self._scroll.winfo_ismapped():
            self._scroll.pack(side="right", fill="y", padx=(0, 4), pady=8, before=self.tree)
        elif not needed:
            self._scroll.pack_forget()
        self._scroll.set(first, last)

    def tag(self, name: str, **colors: str) -> None:
        """Цвета строк с этой пометкой: background и foreground — имена из COLORS."""
        self._tags[name] = colors
        self._paint_tags()

    def _paint_tags(self) -> None:
        for name, colors in self._tags.items():
            self.tree.tag_configure(name, **{key: shade(value) for key, value in colors.items()})

    def _set_appearance_mode(self, mode_string: str) -> None:
        super()._set_appearance_mode(mode_string)
        self._style()
        self._paint_tags()

    def _style(self) -> None:
        """Treeview не меняет цвета вслед за темой, а высоту строк — за масштабом экрана."""
        style = ttk.Style(self)
        if style.theme_use() != "clam":
            # «vista» в Windows игнорирует цвета строк; clam их уважает.
            style.theme_use("clam")

        def font(name: str) -> tuple[str, int]:
            family, size = FONTS[name]
            return family, -round(size * self._scale)

        style.configure(
            self._style_name,
            background=shade("input"),
            fieldbackground=shade("input"),
            foreground=shade("text"),
            rowheight=round(32 * self._scale),
            font=font("body"),
            borderwidth=0,
        )
        style.configure(
            f"{self._style_name}.Heading",
            background=shade("input"),
            foreground=shade("text_muted"),
            font=font("caption"),
            borderwidth=0,
            relief="flat",
            padding=(4, 6),
        )
        style.map(f"{self._style_name}.Heading", background=[("active", shade("surface_hover"))])
        style.map(
            self._style_name,
            background=[("selected", shade("accent_soft"))],
            foreground=[("selected", shade("text"))],
        )
        style.layout(self._style_name, [("Treeview.treearea", {"sticky": "nswe"})])


def popup_menu(master: tk.Misc, items: Sequence[tuple[str, Callable[[], None]] | None]) -> tk.Menu:
    """Меню действий под курсором; None — разделитель."""
    menu = tk.Menu(
        master,
        tearoff=0,
        bg=shade("surface"),
        fg=shade("text"),
        activebackground=shade("accent_soft"),
        activeforeground=shade("text"),
        relief="flat",
        bd=1,
        font=(_FAMILY, 10),
    )
    for item in items:
        if item is None:
            menu.add_separator()
        else:
            menu.add_command(label=item[0], command=item[1])
    menu.tk_popup(master.winfo_pointerx(), master.winfo_pointery())
    return menu
