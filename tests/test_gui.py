"""Окно программы: страницы, запуск, ход заданий, проверка текста. Окна скрыты."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import customtkinter as ctk

import transcribe_gui
from a2t_lib import api, document, gui_actions, gui_jobs, gui_models, jobs, review_window
from a2t_lib.document import edit_document, open_document
from a2t_lib.gui_dialogs import RolesDialog, SpeakersDialog
from a2t_lib.gui_jobs import Snapshot
from a2t_lib.gui_widgets import COLORS, ListRow, shorten
from a2t_lib.hypotheses import RunData, data_path, save_data, spread_words
from a2t_lib.models import find_model

TEXT = """# Высокоточный транскрипт | встреча.m4a | v3_e2e_rnnt

[00:00:01] Ведущий: Добрый день. Как прошла неделя?

[00:00:05] Гость: Хорошо. Ездили на дачу. А вы как?

[00:00:12] Ведущий: Тоже неплохо.

[00:00:15] Гость: Мы посадили яблоню и сливу.
"""
HEARD = "хорошо ездили на реку а вы как"


def make_transcript(folder, name="встреча"):
    """Расшифровка с данными моделей: во второй реплике две модели услышали другое."""
    txt = folder / f"{name}_high_accuracy.txt"
    txt.write_text(TEXT, encoding="utf-8", newline="\n")
    chunks = []
    for entry, end in zip(open_document(txt).entries, (5, 12, 15, 19), strict=True):
        heard = HEARD if "дачу" in entry.text else entry.text
        words = [[w.text, w.start, w.end] for w in spread_words(entry.text, entry.start, end)]
        chunk = {"start": entry.start, "end": end, "final": entry.text, "words": words}
        chunks.append({**chunk, "primary": entry.text, "verify": heard, "third": heard})
    models = {"primary": "v3_e2e_rnnt", "verify": "v3_e2e_ctc", "third": "v4_rnnt"}
    save_data(data_path(txt), RunData(models=models, chunks=chunks))
    return txt


class WindowCase(unittest.TestCase):
    """Временные папки вместо настоящих: настройки и задания пользователя не задеваются."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.library = cls.dir / "расшифровки"
        cls.library.mkdir()
        cls.txt = make_transcript(cls.library)
        home = cls.dir / "home"
        home.mkdir()
        settings = {"library_dir": str(cls.library), "profile": "duo", "diarize": False}
        (home / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        places = {"A2T_HOME": str(home), "APPDATA": str(cls.dir / "appdata")}
        for patch in (
            mock.patch.dict(os.environ, places),
            mock.patch.object(gui_jobs, "gpu_load", return_value=None),
        ):
            patch.start()
            cls.addClassCleanup(patch.stop)

    def patch(self, target, name, **kwargs):
        patch = mock.patch.object(target, name, **kwargs)
        self.addCleanup(patch.stop)
        return patch.start()


class AppTests(WindowCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.app = transcribe_gui.TranscribeApp()
        cls.app.withdraw()
        # Снимки заданий тесты подают сами.
        cls.app.watcher.stop()
        cls.app.after_cancel(cls.app._poll_id)
        cls.addClassCleanup(cls.app.destroy)

    def setUp(self):
        self.app.apply_snapshot(Snapshot([]))
        self.app._own.clear()
        self.run_page = self.app.page("run")
        self.run_page.selected = []
        self.audio = self.dir / "новая запись.m4a"
        self.audio.write_bytes(b"x")
        self.started = self.patch(jobs, "start", return_value={"id": "7"})
        self.patch(gui_actions, "missing_models", return_value=[])
        self.patch(api, "package_problem", return_value="")
        self.patch(api, "engine_problem", return_value="")
        self.ask = self.patch(gui_actions.messagebox, "askyesno", return_value=False)
        self.error = self.patch(gui_actions.messagebox, "showerror")

    def job(self, **values):
        base = {"id": "7", "kind": "transcribe", "status": jobs.RUNNING, "origin": jobs.API}
        status = values.get("status", jobs.RUNNING)
        base |= {"title": "встреча.m4a", "status_title": jobs.STATUS_TITLES[status]}
        return {**base, "progress": 0.4, "phase": "распознавание", **values}

    def test_every_page_opens(self):
        for page_id in transcribe_gui.PAGES:
            self.app.show_page(page_id)
            self.app.update()
            self.assertEqual(self.app.current, page_id)
        self.app.show_page("run")

    def test_recordings_are_queued_once_and_started(self):
        second = self.dir / "вторая.mp3"
        second.write_bytes(b"x")
        self.assertEqual(self.run_page.start_btn.cget("state"), "disabled")
        self.app._on_drop([self.audio, second, self.audio])
        self.assertCountEqual(self.run_page.selected, [self.audio, second])
        self.assertEqual(self.run_page.start_btn.cget("text"), "Расшифровать 2 записи")
        self.run_page.remove_file(second)
        self.run_page.start()
        self.error.assert_not_called()
        (kind, params), options = self.started.call_args
        self.assertEqual((kind, options["origin"]), ("transcribe", jobs.WINDOW))
        self.assertEqual([Path(p).name for p in params["audio"]], [self.audio.name])
        self.assertEqual(self.run_page.selected, [])
        self.assertIn("7", self.app._own)

    def test_nothing_starts_without_a_yes(self):
        model = find_model("v4_rnnt")
        with mock.patch.object(gui_actions, "missing_models", return_value=[model]):
            self.assertFalse(self.app.actions.transcribe([self.audio]))
        self.assertIn(model.title, self.ask.call_args.args[1])
        # Готовый текст с правками не затирается молча.
        known = self.library / "встреча.m4a"
        known.write_bytes(b"x")
        self.addCleanup(known.unlink)
        self.assertFalse(self.app.actions.transcribe([known]))
        self.assertIn("Заменить", self.ask.call_args.args[1])
        self.started.assert_not_called()

    def test_running_job_then_result(self):
        self.app.apply_snapshot(Snapshot([self.job()]))
        row = self.run_page.rows["7"]
        self.assertIn("40% · Расшифровка", row.line.cget("text"))
        self.assertIn("по команде", row.line.cget("text"))
        self.assertEqual(self.app.nav["run"].badge.cget("text"), "1")
        files = [{"audio": "встреча.m4a", "txt": str(self.txt), "status": jobs.DONE}]
        done = self.job(status=jobs.DONE, files=files, finished="2026-12-30T12:00:00")
        self.app.apply_snapshot(Snapshot([done]))
        self.assertEqual(self.run_page.rows, {})
        (row,) = self.run_page.done_box.winfo_children()
        self.assertIsInstance(row, ListRow)
        self.assertEqual(self.app._running, set())

    def test_failed_job_says_why_and_offers_to_resume(self):
        self.app.apply_snapshot(Snapshot([self.job(status=jobs.ERROR, error="Нет места")]))
        row = self.run_page.rows["7"]
        self.assertIn("Нет места", row.line.cget("text"))
        self.assertEqual(row.line.cget("text_color"), COLORS["danger_text"])
        self.assertTrue(row.resume_btn.winfo_manager())
        self.assertFalse(row.stop_btn.winfo_manager())
        resume = self.patch(jobs, "resume")
        row.resume_btn.invoke()
        resume.assert_called_once_with("7")

    def test_long_own_job_is_announced(self):
        notify = self.patch(transcribe_gui, "notify_finished")
        times = {"running": "2026-12-30T12:00:00", "finished": "2026-12-30T12:05:00"}
        for own in (False, True):
            if own:
                self.app.watch("7")
            self.app.apply_snapshot(Snapshot([self.job()]))
            self.app.apply_snapshot(Snapshot([self.job(status=jobs.DONE, **times)]))
        notify.assert_called_once()

    def test_search_opens_the_reply(self):
        self.app.show_page("library")
        page = self.app.pages["library"]
        deadline = time.monotonic() + 10
        while not page.rows and time.monotonic() < deadline:
            self.app.update()
            time.sleep(0.02)
        self.assertEqual([row.title for row in page.rows], ["встреча"])
        page.query.set("ЯБЛОНЮ")
        page._search()
        page.hits.tree.selection_set("0")
        self.assertEqual(page.selected(), (self.txt, 3))
        review = self.patch(self.app, "review")
        page.open_selected()
        review.assert_called_once_with(self.txt, 3)
        page.query.set("")
        page._search()
        self.assertIsNone(page.selected())

    def test_models_page_tells_what_to_download(self):
        self.patch(gui_models, "is_downloaded", side_effect=lambda name: name == "v3_e2e_rnnt")
        self.patch(gui_models, "package_problem", return_value="")
        page = self.app.page("models")
        page.shown()
        rows = {row.model.id: row for row in page.rows}
        self.assertEqual(rows["v3_e2e_rnnt"].state_lbl.cget("text"), "используется")
        self.assertEqual(rows["v4_rnnt"].button.cget("text"), "Скачать")
        self.patch(gui_actions, "package_problem", return_value="")
        rows["v4_rnnt"].button.invoke()
        self.assertEqual(self.started.call_args.args, ("download", {"models": ["v4_rnnt"]}))
        title = rows["v4_rnnt"].model.title
        page.show(Snapshot([self.job(kind="download", title=title)]))
        self.assertEqual(rows["v4_rnnt"].state_lbl.cget("text"), "скачивается 40%")

    def test_settings_change_what_starts(self):
        page = self.app.page("settings")
        self.addCleanup(self.app.options.choose_profile, "duo")
        self.app.options.choose_profile("max")
        self.assertIn("GigaAM Multilingual-v2", self.run_page.models_text.cget("text"))
        self.assertIsNotNone(page.bot)
        self.app.actions.transcribe([self.audio])
        self.assertEqual(len(self.started.call_args.args[1]["voters"]), 2)

    def test_whisper_does_not_check_itself(self):
        def titles(name):
            return [item[0] for item in self.app.actions.menu(self.library / name) if item]

        self.assertIn("Второе мнение: Whisper", titles("встреча_high_accuracy.txt"))
        self.assertNotIn("Второе мнение: Whisper", titles("встреча_final.txt"))

    def test_voices_again_need_recognition_data(self):
        audio = self.library / "встреча.wav"
        audio.write_bytes(b"x")
        self.addCleanup(audio.unlink)
        dialog = SpeakersDialog(self.app, self.txt)
        dialog.withdraw()
        dialog.count.set("3")
        dialog._show_names()
        dialog.names[2].set("Ребёнок")
        dialog.apply()
        self.error.assert_not_called()
        kind, params = self.started.call_args.args
        self.assertEqual((kind, params["num_speakers"]), ("speakers", 3))
        # Назван только третий: его имя не достаётся первому.
        self.assertEqual(params["speaker_names"], ["", "", "Ребёнок"])

    def test_closing_with_own_job_asks(self):
        ask = self.patch(transcribe_gui.messagebox, "askyesnocancel", return_value=None)
        destroy = self.patch(self.app, "destroy")
        cancel = self.patch(jobs, "cancel")
        self.app.apply_snapshot(Snapshot([self.job()]))
        self.app.close()  # чужое задание: спрашивать не о чем
        ask.assert_not_called()
        destroy.assert_called_once()
        self.app.watch("7")
        self.app.close()
        destroy.assert_called_once()
        ask.return_value = False
        self.app.close()
        cancel.assert_called_once_with("7")
        self.assertEqual(destroy.call_count, 2)


class ReviewTests(WindowCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.root = ctk.CTk()
        cls.root.withdraw()
        cls.addClassCleanup(cls.root.destroy)

    def setUp(self):
        make_transcript(self.library)
        self.window = review_window.ReviewWindow(self.root, open_document(self.txt))
        self.window.withdraw()
        self.addCleanup(lambda: self.window.winfo_exists() and self.window.destroy())
        self.ask = self.patch(review_window.messagebox, "askyesnocancel", return_value=None)

    def type(self, text):
        self.window.editor.delete("1.0", "end")
        self.window.editor.insert("1.0", text)
        self.window._commit()

    def texts(self):
        return [entry.text for entry in open_document(self.txt).entries]

    def test_edit_is_saved_with_a_copy_of_the_previous_version(self):
        self.window.select(2)
        self.assertEqual(self.window.save_btn.cget("state"), "disabled")
        self.type("Тоже хорошо.")
        self.assertTrue(self.window.title().startswith("• "))
        self.assertTrue(self.window.save())
        self.assertEqual(self.texts()[2], "Тоже хорошо.")
        self.assertTrue(any((self.library / ".history").iterdir()))
        self.assertFalse(self.window._dirty)

    def test_disputed_reply_is_marked_and_variant_is_taken(self):
        tree = self.window.table.tree
        self.assertEqual(tree.set("1", "n"), "2 ?")
        self.assertEqual(tree.set("0", "n"), "1")
        self.window.next_disputed()
        self.assertEqual(self.window._current, 1)
        (variant,) = document.variants_of(self.window.doc, 1)
        self.window.take(variant, next(iter(variant.heard.values())))
        self.assertEqual(self.window.entries[1].text, "Хорошо. Ездили на реку. А вы как?")

    def test_roles(self):
        self.window.select(2)
        self.window._speaker_by_key(2)
        self.assertEqual(self.window.entries[2].speaker, "Гость")
        dialog = RolesDialog(self.window, self.window.speakers(), self.window.rename)
        dialog.withdraw()
        dialog._names["Гость"].set("Сосед: слева")
        dialog.apply()
        self.assertEqual(self.window.speakers(), ["Ведущий", "Сосед слева"])
        self.window.save()
        self.assertEqual(open_document(self.txt).entries[2].speaker, "Сосед слева")

    def test_split_gives_the_second_part_to_another_person_and_join_returns(self):
        self.window.select(1)
        self.window.editor.mark_set("insert", "1.24")
        self.window.split_at_cursor()
        self.window._speaker_by_key(1)
        entries = self.window.entries
        self.assertEqual([e.text for e in entries[1:3]], ["Хорошо. Ездили на дачу.", "А вы как?"])
        self.assertEqual(entries[2].speaker, "Ведущий")
        self.assertGreater(entries[2].start, entries[1].start)
        self.window.join_previous()
        self.assertEqual(entries[1].text, "Хорошо. Ездили на дачу. А вы как?")
        self.assertEqual(len(entries), 4)

    def edit_outside(self):
        """Так же правят команды: через document.edit_document."""
        revision = open_document(self.txt).revision
        edit_document(self.txt, [{"op": "text", "n": 1, "text": "Привет!"}], revision=revision)
        self.window._seen_change = 0
        self.window._check_file()

    def test_changes_made_outside_appear(self):
        self.window.select(3)
        self.edit_outside()
        self.assertEqual(self.window.entries[0].text, "Привет!")
        self.assertEqual(self.window._current, 3)

    def test_conflict_asks_whose_version_to_keep(self):
        self.window.select(2)
        self.type("Мой вариант.")
        self.edit_outside()
        self.assertEqual(self.window.entries[2].text, "Мой вариант.")
        self.assertFalse(self.window.save())  # «Отмена»: ни одна версия не пропала
        self.assertEqual(self.texts()[2], "Тоже неплохо.")
        self.ask.return_value = True
        self.assertTrue(self.window.save())
        self.assertEqual(self.texts()[2], "Мой вариант.")
        self.assertEqual(self.texts()[0], "Добрый день. Как прошла неделя?")

    def test_closing_with_changes(self):
        self.window.select(2)
        self.type("Не сохранять.")
        self.assertFalse(self.window.close())
        self.assertTrue(self.window.winfo_exists())
        self.ask.return_value = False
        self.assertTrue(self.window.close())
        self.assertEqual(self.texts()[2], "Тоже неплохо.")


class WidgetTests(unittest.TestCase):
    def test_long_name_keeps_both_ends(self):
        self.assertEqual(shorten("короткое.m4a", 20), "короткое.m4a")
        name = shorten("Очень длинное название встречи 12 декабря.m4a", 24)
        self.assertEqual(len(name), 24)
        self.assertTrue(name.startswith("Очень длинное") and name.endswith("бря.m4a"))


if __name__ == "__main__":
    unittest.main()
