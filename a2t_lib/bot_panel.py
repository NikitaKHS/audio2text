"""Раздел «Telegram-бот» в настройках окна и расшифровка его записей фоновым заданием."""

from __future__ import annotations

import threading
import time
import tkinter as tk
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import customtkinter as ctk

from a2t_lib import api, jobs
from a2t_lib.gui_state import State
from a2t_lib.gui_widgets import FieldCombo, FieldEntry, SecondaryButton, Text, ToggleRow
from a2t_lib.telegram_bot import CLOUD_API, MODES, BotConfig, TelegramBot, parse_allowed_ids

POLL_S = 1.0


def run_bot_transcription(
    audio: Path,
    output_dir: Path,
    options: dict[str, Any],
    progress: Callable[[float], None],
    stopped: Callable[[], bool] = lambda: False,
) -> Path:
    """Ставит запись в общую очередь заданий и ждёт. Возвращает путь к TXT с таймкодами."""
    plan = api.plan_transcription([audio], **{**options, "output_dir": str(output_dir)})
    job = jobs.start("transcribe", plan.params, title=audio.name, origin=jobs.BOT)
    while job["status"] in jobs.ACTIVE:
        if stopped():
            raise RuntimeError("Бот выключен, расшифровка продолжится на компьютере")
        progress(float(job.get("progress") or 0))
        time.sleep(POLL_S)
        job = jobs.status(job["id"], log_lines=0)
    done = [item for item in job.get("files") or () if item.get("txt")]
    if job["status"] != jobs.DONE or not done:
        raise RuntimeError(str(job.get("error") or job["status_title"]))
    return Path(done[0]["txt"])


class BotPanel(ctk.CTkFrame):
    """Настройки бота. Бот отвечает, пока открыто окно."""

    def __init__(self, master, options: State, **kwargs) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self._choices = options
        # Копия настроек: переменные Tk нельзя читать из потока бота.
        self._plans: dict[str, dict[str, Any]] = {}
        self._bot: TelegramBot | None = None
        self._status_text = "Выключен"
        self.settings = BotConfig.load()

        self.enabled_var = tk.BooleanVar(self, value=False)
        self.token_var = tk.StringVar(self, value=self.settings.token)
        self.ids_var = tk.StringVar(self, value=" ".join(map(str, self.settings.allowed_ids)))
        default = self.settings.default_mode
        self.mode_var = tk.StringVar(self, value=default if default in MODES else "russian")
        local = "" if self.settings.api_base == CLOUD_API else self.settings.api_base
        self.api_var = tk.StringVar(self, value=local)
        self.status_var = tk.StringVar(self, value=self._status_text)

        ToggleRow(self, "Принимать записи", "", self.enabled_var).pack(fill="x")
        Text(self, self.status_var, "caption", "text_secondary", wrap=True).pack(
            fill="x", pady=(2, 10)
        )
        FieldEntry(self, "Токен от @BotFather", self.token_var, show="•").pack(
            fill="x", pady=(0, 10)
        )
        FieldEntry(
            self, "Кому отвечать: Telegram ID через пробел", self.ids_var, "Чужим бот откажет"
        ).pack(fill="x", pady=(0, 10))
        FieldCombo(self, "Режим по умолчанию", self.mode_var, MODES).pack(fill="x", pady=(0, 10))
        FieldEntry(
            self,
            "Свой сервер Bot API для файлов больше 20 МБ",
            self.api_var,
            "Не обязательно, например http://127.0.0.1:8081",
        ).pack(fill="x", pady=(0, 10))
        SecondaryButton(self, text="Применить", width=120, command=self._restart).pack(anchor="w")

        self.enabled_var.trace_add("write", lambda *_: self._on_toggle())
        self._refresh()
        if self.settings.enabled and self.settings.token:
            self.enabled_var.set(True)

    # ── Настройки ────────────────────────────────────────────────────────────

    def _collect_config(self) -> BotConfig:
        return replace(
            self.settings,
            token=self.token_var.get().strip(),
            allowed_ids=parse_allowed_ids(self.ids_var.get()),
            api_base=self.api_var.get().strip().rstrip("/") or CLOUD_API,
            default_mode=self.mode_var.get(),
            enabled=self.enabled_var.get(),
        )

    def _save_config(self) -> None:
        self.settings = self._collect_config()
        try:
            self.settings.save()
        except OSError as exc:
            self._status_text = f"Не удалось сохранить настройки: {exc}"

    def _on_toggle(self) -> None:
        self._save_config()
        if self.enabled_var.get():
            self._start_bot()
        else:
            self.stop()
            self._status_text = "Выключен"

    def _restart(self) -> None:
        if self.enabled_var.get():
            self.stop()
            self._on_toggle()
        else:
            self._status_text = "Настройки сохранены"
            self._save_config()

    # ── Работа ───────────────────────────────────────────────────────────────

    def _start_bot(self) -> None:
        config = self.settings
        if not config.token:
            self.enabled_var.set(False)
            self._status_text = "Укажите токен, его выдаёт @BotFather"
            return
        self._status_text = "Подключаюсь к Telegram…"

        def transcribe(audio: Path, mode: str, out: Path, progress) -> Path:
            return run_bot_transcription(
                audio, out, self._plans[mode], progress, lambda: self._bot is not bot
            )

        bot = TelegramBot(config, transcribe)
        self._bot = bot

        def connect() -> None:
            try:
                bot.start()
            except Exception as exc:
                self._status_text = f"Не удалось подключиться: {exc}"
                return
            if config.allowed_ids:
                who = f"отвечает: {', '.join(map(str, config.allowed_ids))}"
            else:
                who = "никому не отвечает. Напишите боту, он покажет ваш ID; впишите его ниже"
            self._status_text = f"Работает: @{bot.username}, {who}"

        threading.Thread(target=connect, daemon=True).start()

    def _refresh(self) -> None:
        self._plans = self._snapshot()
        if self.status_var.get() != self._status_text:
            self.status_var.set(self._status_text)
        self._refresh_after = self.after(500, self._refresh)

    def _snapshot(self) -> dict[str, dict[str, Any]]:
        try:
            return {mode: self._choices.job_options(mode) for mode in MODES}
        except ValueError:  # в поле Whisper сейчас не число: действуют прежние настройки
            return self._plans

    def stop(self) -> None:
        if self._bot:
            self._bot.stop()
            self._bot = None

    def destroy(self) -> None:
        self.stop()
        try:
            self.after_cancel(self._refresh_after)
        except (AttributeError, tk.TclError):
            pass
        super().destroy()
