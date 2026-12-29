"""Nemotron 3: вероятности голосов → реплики, выбор модели разделения, признаки."""

import sys
import unittest
from unittest import mock

import numpy as np

from a2t_lib import diarize, nemotron
from a2t_lib.diarize import DiarizationOptions, SpeakerTurn


def probabilities(*spans, frames=1000, voices=8):
    """spans: (голос, с кадра, по кадр, вероятность)."""
    out = np.full((frames, voices), 0.02, dtype=np.float32)
    for voice, start, end, value in spans:
        out[start:end, voice] = value
    return out


class TurnsTests(unittest.TestCase):
    def test_two_voices_in_arrival_order(self):
        turns = nemotron.turns_from_probabilities(
            probabilities((0, 0, 300, 0.9), (1, 350, 700, 0.8))
        )
        self.assertEqual(
            turns, [SpeakerTurn(0.0, 3.0, "SPEAKER_00"), SpeakerTurn(3.5, 7.0, "SPEAKER_01")]
        )

    def test_overlap_goes_to_the_more_probable_voice(self):
        turns = nemotron.turns_from_probabilities(
            probabilities((0, 0, 500, 0.7), (1, 200, 300, 0.95))
        )
        self.assertEqual([t.speaker[-1] for t in turns], ["0", "1", "0"])
        self.assertEqual((turns[1].start, turns[1].end), (2.0, 3.0))

    def test_fixed_number_gives_extra_voice_to_the_second_best(self):
        probs = probabilities((0, 0, 400, 0.9), (1, 400, 800, 0.9), (2, 800, 900, 0.9))
        probs[800:900, 1] = 0.4  # модель почти уверена, что это тоже второй голос
        turns = nemotron.turns_from_probabilities(probs, num_speakers=2)
        self.assertEqual({t.speaker for t in turns}, {"SPEAKER_00", "SPEAKER_01"})
        self.assertAlmostEqual(turns[-1].end, 9.0)
        self.assertEqual(turns[-1].speaker, "SPEAKER_01")

    def test_auto_keeps_real_third_voice_and_drops_scraps(self):
        frames = 60_000
        base = ((0, 0, 30_000, 0.9), (1, 30_000, 50_000, 0.9))
        real = nemotron.turns_from_probabilities(
            probabilities(*base, (2, 50_000, 55_000, 0.9), frames=frames)
        )
        self.assertEqual(len({t.speaker for t in real}), 3)
        scraps = nemotron.turns_from_probabilities(
            probabilities(*base, (2, 50_000, 50_050, 0.9), frames=frames)
        )
        self.assertEqual(len({t.speaker for t in scraps}), 2)

    def test_short_pause_does_not_break_a_turn(self):
        turns = nemotron.turns_from_probabilities(
            probabilities((0, 0, 100, 0.9), (0, 120, 300, 0.9), (0, 400, 500, 0.9))
        )
        self.assertEqual([(t.start, t.end) for t in turns], [(0.0, 3.0), (4.0, 5.0)])

    def test_silence_gives_no_turns(self):
        self.assertEqual(nemotron.turns_from_probabilities(probabilities()), [])
        self.assertEqual(nemotron.turns_from_probabilities(np.zeros((0, 8))), [])


class EngineChoiceTests(unittest.TestCase):
    def _resolve(self, **problems):
        with mock.patch.object(diarize, "engine_problem", side_effect=lambda e: problems.get(e)):
            return diarize.resolve_engine("auto")

    def test_auto_prefers_nemotron(self):
        self.assertEqual(self._resolve(pyannote="", nemotron=""), "nemotron")
        self.assertEqual(self._resolve(pyannote="", nemotron="старый пакет"), "pyannote")
        self.assertEqual(self._resolve(pyannote="нет", nemotron="нет"), "nemotron")

    def test_explicit_choice_is_kept(self):
        self.assertEqual(diarize.resolve_engine("nemotron"), "nemotron")

    def test_unknown_engine_is_explained(self):
        self.assertIn("Неизвестная", diarize.engine_problem("sortformer"))

    def test_diarize_audio_calls_nemotron(self):
        turns = [SpeakerTurn(0, 1, "SPEAKER_00")]
        options = DiarizationOptions(enabled=True, engine="nemotron")
        with mock.patch.object(nemotron, "diarize", return_value=turns) as run:
            result = diarize.diarize_audio("x.m4a", options, audio=np.zeros(10, np.float32))
        self.assertEqual(result, turns)
        self.assertIs(run.call_args.args[1], options)


@unittest.skipUnless("torch" in sys.modules or diarize.diarization_package_installed(), "torch")
class FeatureTests(unittest.TestCase):
    def test_blocks_do_not_change_the_spectrum(self):
        audio = np.random.default_rng(0).standard_normal(16_000 * 3).astype(np.float32) * 0.1
        whole, mask = nemotron.log_mel(audio)
        with mock.patch.object(nemotron, "FEATURE_BLOCK_FRAMES", 37):
            parts, _ = nemotron.log_mel(audio)
        self.assertEqual(tuple(whole.shape), (1, 301, 128))
        self.assertEqual(int(mask.sum()), 300)
        self.assertLess(float((whole - parts).abs().max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
