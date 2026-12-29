"""Действия окна: запуск заданий, вопросы пользователю, открытие файлов.

Страницы сами ничего не считают: вся тяжёлая работа — фоновые задания, те же, что у команд.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING, Any

from a2t_lib import api, document, jobs
from a2t_lib.diarize import engine_problem, resolve_engine
from a2t_lib.document import DocumentError
from a2t_lib.models import find_model, is_downloaded, missing_models, package_problem
from a2t_lib.summary import DEFAULT_MODEL, DEFAULT_NUM_CTX
from a2t_lib.transcript_io import transcript_files
from a2t_lib.workspace import PROJECT_ROOT

if TYPE_CHECKING:
    from transcribe_gui import TranscribeApp

TITLE = "audio2text"
SECOND_OPINION = "large-v3"
KNOWN_ERRORS = (api.ApiError, DocumentError, jobs.JobError, OSError, ValueError)


def plural(number: int, one: str, few: str, many: str) -> str:
    """«1 запись», «3 записи», «5 записей»."""
    if number % 10 == 1 and number % 100 != 11:
        word = one
    elif 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14:
        word = few
    else:
        word = many
    return f"{number} {word}"


def size_text(megabytes: float) -> str:
    if megabytes < 1000:
        return f"{megabytes:.0f} МБ"
    return f"{megabytes / 1000:.1f} ГБ".replace(".", ",")


def open_path(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


class Actions:
    def __init__(self, app: TranscribeApp) -> None:
        self.app = app

    def error(self, exc: Exception | str) -> None:
        messagebox.showerror(TITLE, str(exc), parent=self.app)

    def _ask(self, title: str, text: str) -> bool:
        return messagebox.askyesno(title, text, parent=self.app)

    def _start(self, kind: str, params: dict[str, Any], title: str) -> bool:
        """Создаёт задание от имени окна; о его окончании окно сообщит."""
        try:
            job = jobs.start(kind, params, title=title, origin=jobs.WINDOW)
        except (*KNOWN_ERRORS, subprocess.SubprocessError) as exc:
            self.error(f"Не удалось запустить задание: {exc}")
            return False
        self.app.watch(job["id"])
        return True

    # ── Расшифровка ──────────────────────────────────────────────────────────

    def transcribe(self, files: Sequence[Path]) -> bool:
        """Проверяет настройки, задаёт нужные вопросы и запускает. True — задание создано."""
        options = self.app.options
        if options.diarize and not self._voices_ready():
            return False
        try:
            plan = api.plan_transcription(files, **options.job_options())
        except KNOWN_ERRORS as exc:
            self.error(exc)
            return False
        missing = missing_models(plan.models)
        if missing:
            names = "\n".join(f"• {m.title}, {size_text(m.size_mb)}" for m in missing)
            if not self._ask(
                "Нужно скачать модели",
                f"Перед первой расшифровкой скачаются модели:\n{names}\n\n"
                "Это нужно один раз, дальше интернет не понадобится. Начать?",
            ):
                return False
        if plan.existing:
            names = "\n".join(path.name for path in plan.existing[:8])
            if not self._ask(
                "Расшифровка уже есть",
                f"{names}\n\nЗаменить новой? Прежняя версия вместе с правками останется "
                "в папке .history.",
            ):
                return False
        title = files[0].name
        if len(files) > 1:
            title = plural(len(files), "запись", "записи", "записей")
        options.save()
        return self._start("transcribe", plan.params, title)

    def _voices_ready(self) -> bool:
        """Делить голоса нечем — предлагает расшифровать без разделения."""
        problem = engine_problem(resolve_engine(self.app.options.diarizer.get()))
        if not problem:
            return True
        if not self._ask(
            "Голоса не разделить", f"{problem}\n\nРасшифровать сплошным текстом, без ролей?"
        ):
            return False
        self.app.options.speakers.set("off")
        return True

    # ── Готовая расшифровка ──────────────────────────────────────────────────

    def menu(self, txt: Path) -> list[tuple[str, Any] | None]:
        """Действия с расшифровкой: одни и те же на всех страницах."""
        items: list[tuple[str, Any] | None] = [
            ("Проверить и исправить", lambda: self.app.review(txt)),
            ("Открыть текст", lambda: self.open(txt)),
            ("Показать в папке", lambda: self.reveal(txt)),
            None,
            ("Сохранить в Word…", lambda: self.word(txt)),
            ("Резюме", lambda: self.summary(txt)),
            None,
            ("Разделить голоса заново…", lambda: self.app.speakers_dialog(txt)),
        ]
        # Расшифровку Whisper он сам и проверил бы.
        if not txt.name.endswith("_final.txt"):
            items.append(("Второе мнение: Whisper", lambda: self.opinion(txt)))
        return items

    def open(self, path: Path) -> None:
        if not path.exists():
            self.error(f"Файл не найден:\n{path}")
            return
        try:
            open_path(path)
        except OSError as exc:
            # У .md часто нет программы по умолчанию — откроем в Блокноте.
            if sys.platform == "win32" and path.is_file():
                subprocess.Popen(["notepad.exe", str(path)])
            else:
                self.error(f"Не удалось открыть:\n{exc}")

    def reveal(self, path: Path) -> None:
        if sys.platform == "win32" and path.exists():
            subprocess.Popen(f'explorer /select,"{path}"')
        else:
            self.open(path.parent)

    def word(self, txt: Path) -> None:
        try:
            doc = document.open_document(txt)
        except KNOWN_ERRORS as exc:
            self.error(exc)
            return
        target = filedialog.asksaveasfilename(
            parent=self.app,
            title="Сохранить в Word",
            defaultextension=".docx",
            initialdir=str(txt.parent),
            initialfile=f"{doc.files.stem}.docx",
            filetypes=[("Документ Word", "*.docx")],
        )
        if not target:
            return
        try:
            api.export(
                str(txt),
                format="docx",
                out=target,
                timestamps=self.app.options.docx_timestamps.get(),
                overwrite=True,
            )
        except PermissionError:
            self.error("Не удалось сохранить: похоже, этот документ открыт в Word.")
            return
        except KNOWN_ERRORS as exc:
            self.error(exc)
            return
        if self._ask("Документ сохранён", f"{Path(target).name}\n\nОткрыть?"):
            self.open(Path(target))

    def summary(self, txt: Path) -> None:
        options = self.app.options
        context = options.summary_ctx.get()
        params = {
            "transcript": str(txt),
            "model": options.summary_model.get().strip() or DEFAULT_MODEL,
            "num_ctx": int(context) if context.isdigit() else DEFAULT_NUM_CTX,
        }
        if self._start("summary", params, transcript_files(txt).stem):
            self.app.show_page("run")

    def opinion(self, txt: Path) -> None:
        """Whisper слушает запись целиком: его слова появятся в окне проверки."""
        model = find_model(SECOND_OPINION)
        assert model is not None
        try:
            audio = document.find_audio(document.open_document(txt))
        except KNOWN_ERRORS as exc:
            self.error(exc)
            return
        if audio is None:
            self.error("Рядом с расшифровкой нет записи: слушать нечего.")
            return
        if not is_downloaded(model.id) and not self._ask(
            "Нужно скачать модель", f"{model.title}, {size_text(model.size_mb)}. Скачать?"
        ):
            return
        params = {
            "transcript": str(txt),
            "audio": str(audio),
            "model": model.id,
            "language": "ru",
            "wait_gpu": self.app.options.wait_gpu.get(),
        }
        if self._start("opinion", params, transcript_files(txt).stem):
            self.app.show_page("run")

    def speakers(self, txt: Path, *, count: str, names: Sequence[str], diarizer: str) -> bool:
        """Голоса заново, без распознавания. Ошибки показывает, True — задание создано."""
        try:
            doc = document.open_document(txt)
            audio = document.find_audio(doc)
            if doc.data is None or not doc.data.chunks:
                raise api.ApiError(
                    "Рядом нет данных распознавания (файл .data.json), поэтому голоса заново "
                    "не разделить. Расшифруйте запись ещё раз."
                )
            if audio is None:
                raise api.ApiError("Рядом с расшифровкой нет записи.")
            params = api.speakers_params(
                doc,
                audio,
                speakers=count,
                names=names,
                diarizer=diarizer,
                dictionary=self.app.options.dictionary.get().strip(),
                corrections=self.app.options.corrections.get().strip(),
                wait_gpu=self.app.options.wait_gpu.get(),
            )
        except KNOWN_ERRORS as exc:
            self.error(exc)
            return False
        if not self._start("speakers", params, transcript_files(txt).stem):
            return False
        self.app.show_page("run")
        return True

    # ── Задания ──────────────────────────────────────────────────────────────

    def stop(self, job_id: str) -> None:
        self._job_call(jobs.cancel, job_id)

    def resume(self, job_id: str) -> None:
        self._job_call(jobs.resume, job_id)
        self.app.watch(job_id)

    def forget(self, job_id: str) -> None:
        self._job_call(jobs.forget, job_id)

    def _job_call(self, call: Any, job_id: str) -> None:
        try:
            call(job_id)
        except (*KNOWN_ERRORS, subprocess.SubprocessError) as exc:
            self.error(exc)
        self.app.watcher.poke()

    # ── Модели и установка ───────────────────────────────────────────────────

    def download(self, model_id: str) -> None:
        model = find_model(model_id)
        if model is None:
            return
        if problem := package_problem(model):
            self.error(problem)
            return
        self._start("download", {"models": [model.id]}, model.title)

    def install(self, script_name: str) -> None:
        """Открывает установщик в отдельном окне консоли."""
        script = PROJECT_ROOT / script_name
        if sys.platform != "win32" or not script.is_file():
            requirements = script_name.replace("setup_", "requirements-").replace(".bat", ".txt")
            messagebox.showinfo(
                "Установка",
                f"Выполните в папке программы:\npython -m pip install -r {requirements}",
                parent=self.app,
            )
            return
        try:
            open_path(script)
        except OSError as exc:
            self.error(f"Не удалось запустить установщик:\n{exc}")
            return
        messagebox.showinfo(
            "Установка запущена",
            "Дождитесь слова «Готово» в чёрном окне, затем перезапустите audio2text.",
            parent=self.app,
        )
