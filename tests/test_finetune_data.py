"""Сборка обучающих пар из SRT и вычитки, манифест и WER."""

import tempfile
import unittest
from pathlib import Path

from a2t_lib.finetune_data import (
    UNCLEAR,
    SrtCue,
    build_pairs,
    parse_srt,
    proofread_tokens,
    read_manifest,
    word_error_rate,
    write_manifest,
)

SRT = """1
00:00:00,050 --> 00:00:03,000
Спикер 1: Вот. И на рынке мы купили яблоки.

2
00:00:04,000 --> 00:00:07,500
Спикер 2: А варенье вы варили сами?

3
00:00:08,000 --> 00:00:10,000
Спикер 1: Нет. Сестра варила.
"""

PROOFREAD = """# Рынок — расшифровка

[00:00:00] Гость: Вот. И на рынке мы сразу купили яблоки.

[00:00:04] Ведущий: А варенье из них вы варили сами?

[00:00:08] Гость: Нет. [неразборчиво] Сестра варила.
"""


class TestParsing(unittest.TestCase):
    def test_srt_strips_speaker_labels(self):
        cues = parse_srt(SRT)
        self.assertEqual(len(cues), 3)
        self.assertEqual(cues[0], SrtCue(0.05, 3.0, "Вот. И на рынке мы купили яблоки."))

    def test_proofread_drops_header_times_names_and_marks_unclear(self):
        tokens = proofread_tokens(PROOFREAD)
        self.assertEqual(tokens[:3], ["Вот.", "И", "на"])
        self.assertNotIn("Гость:", tokens)
        self.assertIn(UNCLEAR, tokens)
        # Двоеточие внутри фразы без таймкода — это не имя говорящего.
        self.assertEqual(proofread_tokens("Ну: сказала я"), ["Ну:", "сказала", "я"])
        self.assertEqual(proofread_tokens("[00:01:02] Тётя Оли и Миши Петровых: Да.")[0], "Да.")


class TestPairs(unittest.TestCase):
    def test_pairs_take_proofread_text_and_skip_unclear(self):
        pairs = build_pairs(parse_srt(SRT), proofread_tokens(PROOFREAD))
        self.assertEqual(
            [p.text for p in pairs],
            [
                "Вот. И на рынке мы сразу купили яблоки.",
                "А варенье из них вы варили сами?",
            ],
        )
        self.assertEqual((pairs[1].start, pairs[1].end), (4.0, 7.5))

    def test_ambiguous_boundary_is_skipped(self):
        cues = [SrtCue(0, 2, "раз два"), SrtCue(2, 4, "три четыре")]
        # Между «два» и «три» в вычитке вставлено слово: непонятно, чьё оно.
        self.assertEqual(build_pairs(cues, "раз два пять три четыре".split()), [])

    def test_drifted_text_is_skipped(self):
        cues = [SrtCue(0, 3, "совсем не то что сказали")]
        self.assertEqual(build_pairs(cues, "совсем другие слова в вычитке тут".split()), [])


class TestManifestAndWer(unittest.TestCase):
    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.tsv"
            write_manifest(path, [("audio/a.wav", 1.5, "Привет\tмир")])
            self.assertEqual(read_manifest(path), [(Path(tmp) / "audio/a.wav", 1.5, "Привет мир")])

    def test_wer_ignores_case_and_punctuation(self):
        self.assertEqual(word_error_rate(["Да, всё."], ["да все"]), 0.0)
        self.assertAlmostEqual(
            word_error_rate(["раз два три четыре"], ["раз три четыре пять"]), 0.5
        )


if __name__ == "__main__":
    unittest.main()
