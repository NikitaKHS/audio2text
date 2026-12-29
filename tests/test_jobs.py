"""Фоновые задания: состояние в файлах, отмена, продолжение, отдельный процесс."""

import os
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from a2t_lib import jobs
from a2t_lib.jobs import JobError
from a2t_lib.workspace import FileLock, read_json, write_json


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name) / "home"
        patch = mock.patch.dict(os.environ, {"A2T_HOME": str(self.home)})
        patch.start()
        self.addCleanup(patch.stop)

    def run_with(self, handler, **params):
        job = jobs.start("transcribe", params, title="встреча.m4a", spawn=False)
        code = jobs.run_job(job["id"], {"transcribe": handler})
        return code, jobs.status(job["id"])


class WorkspaceTests(Case):
    def test_lock_belongs_to_one_holder(self):
        first, second = FileLock(self.home / "x.lock"), FileLock(self.home / "x.lock")
        self.assertFalse(first.held_by_someone())
        self.assertTrue(first.acquire())
        self.assertFalse(second.acquire())
        self.assertTrue(second.held_by_someone())
        first.release()
        self.assertFalse(second.held_by_someone())
        with first, self.assertRaises(BlockingIOError):
            second.__enter__()

    def test_lock_outlasts_a_passing_check(self):
        check = FileLock(self.home / "x.lock")
        self.assertTrue(check.acquire())
        release = threading.Timer(0.15, check.release)
        release.start()
        self.addCleanup(release.join)
        with FileLock(self.home / "x.lock") as lock:
            self.assertTrue(lock.held_by_someone())

    def test_json_survives_damage(self):
        path = self.home / "a.json"
        self.assertEqual(read_json(path), {})
        write_json(path, {"имя": 1})
        self.assertEqual(read_json(path), {"имя": 1})
        path.write_text("{", encoding="utf-8")
        self.assertEqual(read_json(path), {})


class JobTests(Case):
    def test_successful_job_keeps_log_progress_and_files(self):
        def handler(job):
            job.log("поехали")
            job.progress(0.5, "фрагмент 1/2")
            job.update(files=[{"audio": "a", "status": "done", "txt": "a.txt"}])

        code, state = self.run_with(handler)
        self.assertEqual((code, state["status"], state["progress"]), (0, jobs.DONE, 1.0))
        self.assertIn("поехали", state["log"][0])
        self.assertEqual(state["files"][0]["txt"], "a.txt")
        self.assertEqual(state["status_title"], "готово")

    def test_error_is_shown_as_text(self):
        def handler(_job):
            raise RuntimeError("Речь не найдена")

        with mock.patch("traceback.print_exc"):
            code, state = self.run_with(handler)
        self.assertEqual((code, state["status"]), (1, jobs.ERROR))
        self.assertEqual(state["error"], "Речь не найдена")

    def test_cancel_stops_at_next_check(self):
        def handler(job):
            jobs.cancel(job.id)
            if job.cancelled():
                raise InterruptedError("Отменено")

        _, state = self.run_with(handler)
        self.assertEqual(state["status"], jobs.CANCELLED)
        again = jobs.resume(state["id"], spawn=False)
        self.assertEqual(again["status"], jobs.QUEUED)
        self.assertFalse((jobs.jobs_dir() / state["id"] / "cancel").exists())

    def test_dead_process_is_reported_as_interrupted(self):
        job = jobs.start("transcribe", {}, title="x", spawn=False)
        folder = jobs.jobs_dir() / job["id"]
        write_json(folder / "state.json", {"status": jobs.RUNNING, "progress": 0.3})
        (folder / "output.txt").write_text("Traceback\nMemoryError: нет памяти\n", "utf-8")
        state = jobs.status(job["id"])
        self.assertEqual(state["status"], jobs.INTERRUPTED)
        self.assertIn("MemoryError", state["error"])
        # Пока процесс жив (держит блокировку), задание идёт.
        with FileLock(folder / "lock"):
            self.assertEqual(jobs.status(job["id"])["status"], jobs.RUNNING)
            with self.assertRaisesRegex(JobError, "уже выполняется"):
                jobs.resume(job["id"], spawn=False)

    def test_resume_keeps_finished_files(self):
        def handler(job):
            job.update(files=[{"audio": "a", "status": "done"}])
            raise RuntimeError("сбой")

        with mock.patch("traceback.print_exc"):
            _, state = self.run_with(handler)
        self.assertEqual(jobs.resume(state["id"], spawn=False)["files"][0]["status"], "done")

    def test_unknown_id_and_kind(self):
        for bad in ("нет", "..", "../x", ""):
            with self.assertRaises(JobError):
                jobs.status(bad)
        with self.assertRaises(JobError):
            jobs.start("нечто", {}, title="x", spawn=False)

    def test_january_job_is_newer_than_december_one(self):
        class Clock(datetime):
            moment = datetime(2026, 12, 31, 23, 59)

            @classmethod
            def now(cls, tz=None):
                return cls.moment

        with mock.patch.object(jobs, "datetime", Clock):
            old = jobs.start("summary", {}, title="декабрь", spawn=False)
            Clock.moment = datetime(2027, 1, 1, 0, 1)
            new = jobs.start("summary", {}, title="январь", spawn=False)
            self.assertEqual([job["id"] for job in jobs.list_jobs()], [new["id"], old["id"]])

    def test_old_finished_jobs_are_pruned(self):
        ids = [self.run_with(lambda job: None)[1]["id"] for _ in range(3)]
        active = jobs.start("transcribe", {}, title="x", spawn=False)["id"]
        jobs.prune(keep=1)
        left = {job["id"] for job in jobs.list_jobs()}
        self.assertIn(active, left)
        self.assertEqual(len(left & set(ids)), 1)

    def test_turn_waits_for_older_job_and_releases_lock_on_cancel(self):
        older = jobs.start("transcribe", {}, title="раньше", spawn=False)["id"]
        seen = []

        def handler(job):
            def finish_older(_seconds):
                seen.append(jobs.status(older)["status"])
                write_json(jobs.jobs_dir() / older / "state.json", {"status": jobs.DONE})

            with mock.patch("a2t_lib.jobs.time.sleep", finish_older):
                lock = job.wait_turn(1000, wait_gpu=False)
            self.assertTrue(lock.held_by_someone())
            lock.release()
            with (
                mock.patch("a2t_lib.hardware.wait_for_gpu", side_effect=InterruptedError("стоп")),
                self.assertRaises(InterruptedError),
            ):
                job.wait_turn(1000, wait_gpu=True)

        with mock.patch.object(jobs.secrets, "token_hex", return_value="zzzz"):
            _, state = self.run_with(handler)
        self.assertEqual(state["status"], jobs.DONE, state)
        self.assertEqual(seen, [jobs.QUEUED])
        self.assertFalse(jobs.gpu_lock().held_by_someone())

    def test_real_process_runs_detached(self):
        job = jobs.start("download", {"models": []}, title="ничего")
        deadline = time.monotonic() + 60
        while (state := jobs.status(job["id"]))["status"] in jobs.ACTIVE:
            self.assertLess(time.monotonic(), deadline, state)
            time.sleep(0.1)
        self.assertEqual(state["status"], jobs.DONE, state)


if __name__ == "__main__":
    unittest.main()
