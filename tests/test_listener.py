"""Повторное прослушивание: окна, выбор моделей, ответы, процесс с моделями."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from a2t_lib import listener
from a2t_lib.accuracy import ChunkText
from a2t_lib.hardware import GpuLoad
from a2t_lib.listener import Ears, ListenError
from a2t_lib.workspace import write_json


class HelperTests(unittest.TestCase):
    def test_long_span_is_cut_with_overlap(self):
        self.assertEqual(listener.windows(5, 20), [(5, 20)])
        cuts = listener.windows(0, 40)
        self.assertEqual((cuts[0][0], cuts[-1][1]), (0, 40))
        self.assertGreater(min(b - a for a, b in cuts), listener.WINDOW_TAIL_S)
        self.assertLessEqual(max(b - a for a, b in cuts), listener.WINDOW_MAX_S)
        for left, right in zip(cuts, cuts[1:], strict=False):
            self.assertAlmostEqual(left[1] - right[0], listener.WINDOW_OVERLAP_S)

    def test_prompt_echo_is_recognised(self):
        prompt = "Разговор о рыбалке, озеро, Матвей."
        self.assertTrue(listener.echoes_prompt("озеро, Матвей", prompt))
        self.assertTrue(listener.echoes_prompt("Да.", prompt))
        self.assertFalse(listener.echoes_prompt("мы поймали большую щуку", prompt))

    def test_default_models_are_the_downloaded_ones(self):
        with (
            mock.patch.object(listener, "is_downloaded", lambda name: name != "large-v3"),
            mock.patch.object(listener, "package_problem", return_value=""),
        ):
            self.assertEqual(
                listener.pick_models(None, "auto"),
                ["v3_e2e_rnnt", "v3_e2e_ctc", "multilingual_v2_rnnt"],
            )
            self.assertEqual(listener.pick_models(None, "cpu"), ["v3_e2e_rnnt", "v3_e2e_ctc"])
        with self.assertRaisesRegex(ListenError, "не подходит"):
            listener.pick_models(["pyannote"], "auto")

    def test_other_languages_are_heard_by_whisper_only(self):
        with (
            mock.patch.object(listener, "is_downloaded", return_value=True) as ready,
            mock.patch.object(listener, "package_problem", return_value=""),
        ):
            self.assertEqual(listener.pick_models(None, "auto", "en"), ["large-v3"])
            ready.return_value = False
            with self.assertRaisesRegex(ListenError, "--download large-v3"):
                listener.pick_models(None, "auto", "en")
        model = mock.Mock()
        model.transcribe.return_value = ([], None)
        for code, expected in (("ru", "ru"), ("EN", "en"), ("auto", None)):
            Ears._whisper(model, None, "", code)
            self.assertEqual(model.transcribe.call_args.kwargs["language"], expected)

    def test_slow_copy_is_longer(self):
        noise = np.random.default_rng(0).normal(0, 0.05, 32_000).astype(np.float32)
        slow = listener.slow_down(noise)
        self.assertAlmostEqual(len(slow) / len(noise), 1 / listener.SLOW_FACTOR, delta=0.05)


class EarsTests(unittest.TestCase):
    def setUp(self):
        self.ears = Ears()
        audio = np.zeros(60 * 16_000, dtype=np.float32)
        self.ears.audio = lambda _path: (audio, audio)

    def listen(self, spans, **kwargs):
        def hear(name, _device, cuts, *_options):
            return [
                ChunkText(f"{name} {len(cut) / 16_000:.0f}", words=(("раз", 0.5, 0.9),))
                for cut in cuts
            ]

        with (
            mock.patch.object(self.ears, "prepare"),
            mock.patch.object(self.ears, "hear", hear),
        ):
            return self.ears.listen(Path("a.m4a"), spans, **kwargs)

    def test_every_model_answers_for_every_span(self):
        first, second = self.listen([(10, 14), (20, 60)], models=["v3_e2e_rnnt", "large-v3"])
        self.assertEqual(
            [(h["model"], h["mode"]) for h in first["heard"]],
            [("v3_e2e_rnnt", "plain"), ("v3_e2e_rnnt", "loud"), ("large-v3", "loud")],
        )
        self.assertEqual(first["heard"][0]["text"], "v3_e2e_rnnt 4")
        # Время слов — от начала записи, а не отрезка.
        self.assertEqual(first["words"], [["раз", 10.5, 10.9]])
        # Длинный отрезок разрезан на три окна.
        self.assertEqual(second["heard"][0]["text"].count(" / "), 2)

    def test_slow_adds_third_reading_and_empty_span_fails(self):
        (only,) = self.listen([(1, 5)], models=["v3_e2e_ctc"], slow=True)
        self.assertEqual([h["mode"] for h in only["heard"]], ["plain", "loud", "slow"])
        with self.assertRaisesRegex(ListenError, "60 с"):
            self.listen([(100, 110)], models=["v3_e2e_ctc"])

    def test_busy_card_is_not_touched(self):
        with (
            mock.patch.object(listener, "ensure_model"),
            mock.patch("a2t_lib.hardware.gpu_load", return_value=GpuLoad(90, 9000, 16376)),
            mock.patch.object(listener, "gpu_lock") as lock,
            mock.patch.object(self.ears, "_load") as load,
        ):
            lock.return_value.held_by_someone.return_value = False
            with self.assertRaisesRegex(ListenError, "device=cpu"):
                self.ears.prepare(["v3_e2e_rnnt"], "auto")
            load.assert_not_called()
            self.ears.prepare(["v3_e2e_rnnt"], "cpu")
            load.assert_called_once_with("v3_e2e_rnnt", "cpu")


class ProcessTests(unittest.TestCase):
    def test_process_starts_answers_and_stops(self):
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
            mock.patch.dict(os.environ, {"A2T_HOME": tmp}),
        ):
            self.assertEqual(listener.loaded_models(), [])
            self.assertFalse(listener.stop())
            answer = listener.request({"command": "status"})
            self.assertEqual(answer, {"ok": True, "models": []})
            with self.assertRaisesRegex(ListenError, "не подходит"):
                listener.listen(Path(tmp) / "a.m4a", [(0, 1)], models=["нет такой"])
            self.assertTrue(listener.stop())
            self.assertFalse(listener.stop())
            # Файл с адресом мёртвого процесса не мешает запустить новый.
            write_json(Path(tmp) / "listener.json", {"address": "нет", "key": "x"})
            self.assertTrue(listener.request({"command": "status"})["ok"])
            self.assertTrue(listener.stop())


if __name__ == "__main__":
    unittest.main()
