"""Выбор пользователя в окне: значения по умолчанию, старые настройки, параметры заданий."""

import os
import tempfile
import tkinter as tk
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock

from a2t_lib import jobs
from a2t_lib.gui_jobs import Snapshot, gpu_status, job_line, left_text, results
from a2t_lib.gui_run import when_text
from a2t_lib.gui_state import State, library_folder
from a2t_lib.hardware import GpuLoad
from a2t_lib.models import CUSTOM_PROFILE, DEFAULT_PROFILE, find_profile
from a2t_lib.settings import load_settings, save_settings


class StateCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        places = {"A2T_HOME": str(self.dir / "home"), "APPDATA": str(self.dir / "appdata")}
        patch = mock.patch.dict(os.environ, places)
        patch.start()
        self.addCleanup(patch.stop)
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)

    def state(self, **saved):
        if saved:
            save_settings(saved)
        return State(self.root)


class StateTests(StateCase):
    def test_first_run_uses_the_best_set_and_splits_voices(self):
        options = self.state().job_options()
        self.assertEqual(options["profile"], DEFAULT_PROFILE)
        self.assertEqual((options["primary"], options["voters"]), ("", []))
        self.assertTrue(options["diarize"])
        self.assertEqual(options["speakers"], "auto")

    def test_no_voices_without_the_package(self):
        state = State(self.root, diarization_ready=False)
        self.assertEqual(state.speakers.get(), "off")
        self.assertFalse(state.job_options()["diarize"])

    def test_old_settings_get_the_new_default_but_keep_own_model(self):
        own = str(self.dir / "own.ckpt")
        state = self.state(primary_model=own, verify_model="v3_e2e_ctc", mode="russian")
        self.assertEqual(state.profile.get(), DEFAULT_PROFILE)
        self.assertEqual(state.voter_names(), list(find_profile(DEFAULT_PROFILE).voters))
        self.assertEqual(state.job_options()["primary"], own)

    def test_choosing_models_by_hand_makes_own_set(self):
        state = self.state()
        state.choose_profile("duo")
        state.voters[0].set("v4_ctc")
        # Уже слушает как проверяющая: второй раз не голосует.
        state.voters[1].set("v3_e2e_ctc")
        state.models_changed()
        self.assertEqual(state.profile.get(), CUSTOM_PROFILE)
        options = state.job_options()
        self.assertEqual((options["primary"], options["verify"]), ("v3_e2e_rnnt", "v3_e2e_ctc"))
        self.assertEqual(options["voters"], ["v4_ctc"])
        state.save()
        again = State(self.root)
        self.assertEqual(again.job_options(), options)
        again.set_voters([])
        again.models_changed()
        self.assertEqual(again.profile.get(), "duo")

    def test_whisper_values_and_wrong_number(self):
        state = self.state(mode="quality")
        state.language.set("de")
        state.whisper["beam_size"].set("7")
        options = state.job_options()
        self.assertEqual((options["mode"], options["language"]), ("whisper", "de"))
        self.assertEqual(options["whisper"]["decode"]["beam_size"], 7)
        self.assertIs(options["whisper"]["resume"], True)
        # Черновик всегда быстрый, что бы ни стояло в тонкой настройке.
        self.assertEqual(state.job_options("fast")["preset"], "fast")
        state.whisper["beam_size"].set("много")
        with self.assertRaisesRegex(ValueError, "beam_size"):
            state.job_options()

    def test_names_follow_the_number_of_people(self):
        state = self.state(speakers="2", speaker_names=["Ведущий", "Гость", "Ребёнок"])
        self.assertEqual(state.job_options()["names"], ["Ведущий", "Гость"])
        state.speakers.set("off")
        self.assertEqual(state.job_options()["names"], [])
        state.save()
        saved = load_settings()
        self.assertFalse(saved["diarize"])
        self.assertEqual(saved["speaker_names"][:3], ["Ведущий", "Гость", "Ребёнок"])

    def test_library_folder_prefers_the_chosen_one(self):
        state = self.state(output_dir=str(self.dir))
        self.assertEqual(library_folder(state), self.dir)
        state.library_dir.set(str(self.dir / "нет такой"))
        self.assertEqual(library_folder(state), self.dir)


class LabelTests(unittest.TestCase):
    def job(self, **values):
        base = {"id": "1", "kind": "transcribe", "status": jobs.RUNNING, "status_title": "идёт"}
        return {**base, "title": "встреча.m4a", **values}

    def test_card_status(self):
        free = GpuLoad(utilization=0, memory_free_mb=14000, memory_total_mb=16000)
        self.assertEqual(gpu_status(Snapshot([], free)), ("Видеокарта свободна", "text_muted"))
        self.assertEqual(gpu_status(Snapshot([self.job()], free))[1], "accent_text")
        waiting = self.job(status=jobs.WAITING)
        busy = GpuLoad(utilization=95, memory_free_mb=3000, memory_total_mb=16000)
        self.assertEqual(gpu_status(Snapshot([waiting], busy))[1], "warning")
        self.assertEqual(gpu_status(Snapshot([]))[0], "Видеокарта не найдена")

    def test_time_left(self):
        now = datetime(2026, 12, 30, 12, 10)
        job = self.job(progress=0.5, running="2026-12-30T12:00:00")
        self.assertEqual(left_text(job, now), "осталось ~10 мин")
        self.assertEqual(left_text({**job, "progress": 0.01}, now), "")
        self.assertIn("меньше минуты", left_text({**job, "progress": 0.99}, now))
        self.assertEqual(left_text({**job, "status": jobs.WAITING}, now), "")

    def test_line_names_the_reason_of_waiting(self):
        waiting = self.job(status=jobs.WAITING, status_title="ждёт видеокарту")
        self.assertEqual(job_line(waiting), "Расшифровка · ждёт видеокарту")

    def test_dates(self):
        today = date(2026, 12, 30)
        self.assertEqual(when_text("2026-12-30T14:05:00", today), "сегодня 14:05")
        self.assertEqual(when_text("2026-12-29T09:10:00", today), "вчера 09:10")
        self.assertEqual(when_text("2026-12-12T09:10:00", today), "12.12 09:10")
        self.assertEqual(when_text("", today), "")

    def test_each_transcript_is_listed_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "встреча_high_accuracy.txt"
            txt.write_text("x", encoding="utf-8")
            files = [
                {"audio": "встреча.m4a", "txt": str(txt), "status": jobs.DONE},
                {"audio": "нет.m4a", "txt": str(txt.with_name("нет.txt")), "status": jobs.DONE},
                {"audio": "сбой.m4a", "status": jobs.ERROR},
            ]
            newer = self.job(status=jobs.DONE, files=files, finished="2026-12-30T12:00:00")
            older = self.job(status=jobs.DONE, files=files, finished="2026-12-29T12:00:00")
            found = results([newer, older])
        self.assertEqual([(r.txt, r.finished) for r in found], [(txt, "2026-12-30T12:00:00")])


if __name__ == "__main__":
    unittest.main()
