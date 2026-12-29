"""Обработчики заданий: несколько записей, продолжение, второе мнение, новые голоса."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from a2t_lib import accuracy, job_handlers, jobs
from a2t_lib.diarize import DiarizationOptions, SpeakerTurn
from a2t_lib.document import open_document
from a2t_lib.hypotheses import RunData, data_path, load_data, save_data, spread_words


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        for patch in (
            mock.patch.dict(os.environ, {"A2T_HOME": str(self.dir / "home")}),
            mock.patch("a2t_lib.models.ensure_model"),
            mock.patch("traceback.print_exc"),
            mock.patch(
                "faster_whisper.audio.decode_audio",
                return_value=np.zeros(16_000 * 20, dtype=np.float32),
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def audio(self, name):
        path = self.dir / name
        path.write_bytes(b"x")
        return path

    def run_job(self, kind, params, job_id=None):
        params = {"wait_gpu": False, **params}
        if job_id is None:
            job_id = jobs.start(kind, params, title="x", spawn=False)["id"]
        else:
            jobs.resume(job_id, spawn=False)
        jobs.run_job(job_id, job_handlers.HANDLERS)
        return jobs.status(job_id)


class TranscribeTests(Case):
    def params(self, *paths):
        return {
            "audio": [str(path) for path in paths],
            "mode": "russian",
            "primary": "v3_e2e_rnnt",
            "verify": "v3_e2e_ctc",
            "voters": ["v4_rnnt", "multilingual_v2_rnnt"],
            "diarize": True,
            "num_speakers": 3,
            "speaker_names": ["Ведущий"],
            "diarizer": "nemotron",
        }

    def test_broken_file_does_not_stop_others_and_resume_skips_done(self):
        good, bad = self.audio("a.m4a"), self.audio("b.m4a")
        (self.dir / "a_high_accuracy.txt").write_text("[00:00:01] Прежний текст\n", "utf-8")
        calls = []

        def fake(audio, **kwargs):
            calls.append((audio.name, kwargs))
            kwargs["progress"](1, 2, 0.0)
            if audio == bad and len(calls) < 3:
                raise RuntimeError("речь не найдена")
            txt = audio.with_name(f"{audio.stem}_high_accuracy.txt")
            txt.write_text("[00:00:01] Новый текст\n", encoding="utf-8")
            return {"txt": txt}

        with mock.patch("a2t_lib.accuracy.transcribe_high_accuracy", fake):
            state = self.run_job("transcribe", self.params(good, bad))
            self.assertEqual(state["status"], jobs.ERROR)
            self.assertIn("b.m4a: речь не найдена", state["error"])
            self.assertEqual([f["status"] for f in state["files"]], ["done", "error"])
            again = self.run_job("transcribe", {}, state["id"])
        self.assertEqual(again["status"], jobs.DONE)
        self.assertEqual([name for name, _ in calls], ["a.m4a", "b.m4a", "b.m4a"])
        options = calls[0][1]["diarization"]
        self.assertEqual((options.num_speakers, options.engine), (3, "nemotron"))
        self.assertEqual(calls[0][1]["voter_names"], ["v4_rnnt", "multilingual_v2_rnnt"])
        # Прежняя расшифровка сохранена.
        copies = list((self.dir / ".history").rglob("a_high_accuracy.txt"))
        self.assertEqual([c.read_text("utf-8") for c in copies], ["[00:00:01] Прежний текст\n"])

    def test_whisper_settings_from_the_window_reach_the_engine(self):
        audio = self.audio("a.m4a")
        seen = []

        def fake(config, **kwargs):
            seen.append(config)
            kwargs["progress"](-100.0, "")
            kwargs["progress"](50.0, "текст")
            return {"final_txt": audio.with_name("a_final.txt")}

        params = {
            "audio": [str(audio)],
            "mode": "whisper",
            "preset": "fast",
            "language": "en",
            "prompt": "Fishing",
            "whisper": {"model": "medium", "save_srt": False, "decode": {"beam_size": 7}},
        }
        with mock.patch("a2t_lib.engine.transcribe_file", fake):
            state = self.run_job("transcribe", params)
        self.assertEqual(state["status"], jobs.DONE, state)
        (config,) = seen
        self.assertEqual((config.model, config.language, config.preset), ("medium", "en", "fast"))
        self.assertEqual((config.params.beam_size, config.params.best_of), (7, 1))
        self.assertFalse(config.save_srt)
        self.assertTrue(state["files"][0]["txt"].endswith("a_final.txt"))


class SummaryTests(Case):
    def test_draft_is_saved_and_missing_ollama_is_explained(self):
        from a2t_lib import summary

        txt = self.dir / "a_final.txt"
        txt.write_text("[00:00:01] Гость: Мы ездили на дачу.\n", encoding="utf-8")
        params = {"transcript": str(txt), "model": "qwen3:14b", "num_ctx": 8192}
        with mock.patch.object(summary, "summarize_transcript", return_value="## Итог\nДача."):
            state = self.run_job("summary", params)
        self.assertEqual(state["status"], jobs.DONE, state)
        self.assertTrue(Path(state["summary"]).is_file())
        missing = summary.OllamaUnavailable("нет")
        with mock.patch.object(summary, "summarize_transcript", side_effect=missing):
            state = self.run_job("summary", params)
        self.assertEqual(state["status"], jobs.ERROR)
        self.assertIn("ollama", state["error"].lower())


class OpinionTests(Case):
    def test_whisper_words_appear_next_to_the_text(self):
        audio = self.audio("a.m4a")
        txt = self.dir / "a_high_accuracy.txt"
        txt.write_text("[00:00:01] Гость: Мы ездили на дачу.\n", encoding="utf-8")
        heard = [SimpleNamespace(start=1.0, end=4.0, text=" Мы ездили на реку. ")]
        model = SimpleNamespace(
            transcribe=lambda *_a, **_k: (iter(heard), SimpleNamespace(duration=20.0))
        )
        with mock.patch("a2t_lib.engine.load_model", return_value=model):
            state = self.run_job(
                "opinion", {"transcript": str(txt), "audio": str(audio), "model": "large-v3"}
            )
        self.assertEqual(state["status"], jobs.DONE, state)
        data = load_data(data_path(txt))
        self.assertEqual(data.opinions["large-v3"][0]["text"], "Мы ездили на реку.")
        self.assertIn("large-v3", open_document(txt).streams)

    def test_words_are_grouped_into_short_phrases(self):
        words = [(f"w{i}", i * 0.3, i * 0.3 + 0.2) for i in range(8)] + [("далеко", 9.0, 9.4)]
        phrases = job_handlers._phrases(words, 100.0)
        self.assertEqual([len(p["text"].split()) for p in phrases], [6, 2, 1])
        self.assertEqual(phrases[-1], {"start": 109.0, "end": 109.4, "text": "далеко"})


class SpeakersTests(Case):
    def test_text_is_split_again_without_recognition(self):
        audio = self.audio("a.m4a")
        txt = self.dir / "a_high_accuracy.txt"
        txt.write_text("[00:00:00] Говорящий 1: Как дела? Хорошо, спасибо.\n", "utf-8")
        chunks = []
        for start, end, text in ((0, 4, "Как дела?"), (5, 9, "Хорошо, спасибо.")):
            words = [[w.text, w.start, w.end] for w in spread_words(text, start, end)]
            chunks.append(
                {"start": start, "end": end, "verify": text, "final": text, "words": words}
            )
        models = {"primary": "v3_e2e_rnnt", "verify": "v3_e2e_ctc"}
        save_data(data_path(txt), RunData(audio="a.m4a", models=models, chunks=chunks))
        turns = [SpeakerTurn(0, 4.5, "A"), SpeakerTurn(4.5, 10, "B")]
        with mock.patch.object(accuracy, "diarize_audio", return_value=turns):
            state = self.run_job(
                "speakers",
                {
                    "transcript": str(txt),
                    "audio": str(audio),
                    "num_speakers": 2,
                    "speaker_names": ["Ведущий", "Гость"],
                    "diarizer": "pyannote",
                },
            )
        self.assertEqual(state["status"], jobs.DONE, state)
        entries = open_document(txt).entries
        self.assertEqual(
            [(e.speaker, e.text) for e in entries],
            [("Ведущий", "Как дела?"), ("Гость", "Хорошо, спасибо.")],
        )
        data = load_data(data_path(txt))
        self.assertEqual((len(data.turns), data.diarizer), (2, "pyannote"))
        self.assertTrue(list((self.dir / ".history").rglob("a_high_accuracy.txt")))

    def test_without_data_or_voices_nothing_is_written(self):
        audio = self.audio("a.m4a")
        txt = self.dir / "a_high_accuracy.txt"
        txt.write_text("[00:00:00] Текст.\n", encoding="utf-8")
        options = DiarizationOptions(enabled=True)
        with self.assertRaisesRegex(RuntimeError, "нет данных распознавания"):
            accuracy.redo_speakers(audio, txt, options)
        chunk = {"start": 0, "end": 2, "verify": "Текст.", "final": "Текст.", "words": []}
        save_data(data_path(txt), RunData(chunks=[chunk]))
        with (
            mock.patch.object(accuracy, "diarize_audio", return_value=[]),
            self.assertRaisesRegex(RuntimeError, "Голоса в записи не найдены"),
        ):
            accuracy.redo_speakers(audio, txt, options)
        self.assertEqual(txt.read_text("utf-8"), "[00:00:00] Текст.\n")


if __name__ == "__main__":
    unittest.main()
