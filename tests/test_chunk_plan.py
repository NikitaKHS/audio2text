"""Нарезка записи на куски для GigaAM: полное покрытие, разрез в паузах."""

import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None

from a2t_lib import accuracy

SR = 16_000
FRAME = accuracy.VAD_FRAME


def frames(seconds: float) -> int:
    return int(seconds * SR) // FRAME


@unittest.skipIf(np is None, "нужен numpy")
class PlanChunksTests(unittest.TestCase):
    def test_covers_speech_and_cuts_inside_pause(self):
        total = 60 * SR
        probs = np.full(total // FRAME, 0.9, dtype=np.float32)
        probs[frames(14.0) : frames(15.0)] = 0.0  # пауза
        chunks = accuracy.plan_chunks(probs, total)
        self.assertEqual(chunks[0].start_sample, 0)
        self.assertEqual(chunks[-1].end_sample, total)
        self.assertTrue(14.0 <= chunks[0].end <= 15.0)
        for left, right in zip(chunks, chunks[1:], strict=False):
            self.assertEqual(left.end_sample, right.start_sample)
        for chunk in chunks:
            self.assertLessEqual(chunk.end - chunk.start, accuracy.CHUNK_MAX_S + 1e-6)
        self.assertEqual([c.index for c in chunks], list(range(len(chunks))))

    def test_quiet_speech_is_not_dropped(self):
        total = 40 * SR
        probs = np.zeros(total // FRAME, dtype=np.float32)
        probs[frames(25.0) : frames(27.0)] = 0.2  # тихий ответ
        chunks = accuracy.plan_chunks(probs, total)
        self.assertTrue(any(c.start <= 25.5 and c.end >= 26.5 for c in chunks))
        # Чистая тишина в начале выброшена, индексы идут подряд.
        self.assertGreater(chunks[0].start, 0)
        self.assertEqual([c.index for c in chunks], list(range(len(chunks))))

    def test_short_audio_is_one_chunk(self):
        total = 5 * SR
        chunks = accuracy.plan_chunks(np.full(total // FRAME, 0.9), total)
        self.assertEqual([(c.start_sample, c.end_sample) for c in chunks], [(0, total)])


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(np is None, "нужен numpy")
class RedecodeTests(unittest.TestCase):
    CHUNK = accuracy.SpeechChunk(0, 0, 10 * SR)

    def test_close_hypotheses_are_kept(self):
        first = accuracy.ChunkText("Мы на этот поезд не успеем.")
        second = accuracy.ChunkText("мы на этот поезд не успеем")

        def refine(chunk, stamps):
            raise AssertionError("переделка не нужна")

        best = accuracy._best_against_verify(first, second, self.CHUNK, refine, 0.86, True)
        self.assertIs(best, first)

    def test_dropped_phrase_is_recovered_from_short_windows(self):
        first = accuracy.ChunkText("На автобусе хожу пешком.")
        second = accuracy.ChunkText("Раньше ездили на автобусе. А теперь? Я чаще хожу пешком.")
        good = accuracy.ChunkText("Ну, раньше ездили на автобусе. А теперь? Я чаще хожу пешком.")
        bad = accuracy.ChunkText("Автобус.")
        best = accuracy._best_against_verify(
            first, second, self.CHUNK, lambda chunk, stamps: [bad, good], 0.86, True
        )
        self.assertIs(best, good)

    def test_level_audio_lifts_quiet_part_only(self):
        t = np.arange(4 * SR) / SR
        tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
        audio = np.concatenate([0.3 * tone, 0.02 * tone, np.zeros(2 * SR, dtype=np.float32)])
        out = accuracy.level_audio(audio)
        loud = slice(SR, 3 * SR)
        quiet = slice(5 * SR, 7 * SR)
        self.assertAlmostEqual(float(np.abs(out[loud]).max()), 0.3, delta=0.02)
        self.assertGreater(float(np.abs(out[quiet]).max()), 0.1)
        self.assertLessEqual(float(np.abs(out[quiet]).max()), 0.02 * accuracy.LEVEL_MAX_GAIN + 1e-3)
        self.assertEqual(float(np.abs(out[-SR // 2 :]).max()), 0.0)
