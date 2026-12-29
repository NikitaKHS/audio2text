"""Тесты разметки говорящих по словам внутри сегмента (без модели)."""

import unittest

from a2t_lib.diarize import SpeakerTurn, TimedWord, render_with_speakers, split_by_speaker
from a2t_lib.postprocess import Segment


def words(*items):
    return [TimedWord(text, start, end) for text, start, end in items]


TURNS = [
    SpeakerTurn(0.0, 1.4, "A"),
    SpeakerTurn(1.4, 2.0, "B"),
    SpeakerTurn(2.0, 5.0, "A"),
]


class SplitBySpeakerTests(unittest.TestCase):
    def test_splits_segment_at_word_boundaries(self):
        seg = Segment(0.0, 5.0, "— Можно спросить? — Угу. — Погода.")
        seg_words = words(
            ("—", 0.0, 0.05),
            ("Можно", 0.1, 0.4),
            ("спросить?", 0.5, 1.3),
            ("—", 1.45, 1.5),
            ("Угу.", 1.5, 1.9),
            ("—", 2.1, 2.15),
            ("Погода.", 2.3, 3.0),
        )
        segments, labels = split_by_speaker([seg], [seg_words], TURNS)
        self.assertEqual([s.text for s in segments], ["Можно спросить?", "Угу.", "Погода."])
        self.assertEqual(labels, ["A", "B", "A"])
        self.assertEqual(segments[0].start, 0.0)
        self.assertEqual(segments[-1].end, 5.0)
        self.assertEqual((segments[1].start, segments[1].end), (1.45, 1.9))

    def test_short_mid_sentence_flip_is_smoothed(self):
        seg = Segment(0.0, 3.0, "Я сегодня пошла домой.")
        seg_words = words(
            ("Я", 0.1, 0.3), ("сегодня", 1.45, 1.9), ("пошла", 2.1, 2.5), ("домой.", 2.6, 2.9)
        )
        segments, labels = split_by_speaker([seg], [seg_words], TURNS)
        self.assertEqual([s.text for s in segments], ["Я сегодня пошла домой."])
        self.assertEqual(labels, ["A"])

    def test_short_answer_after_question_is_kept(self):
        seg = Segment(0.0, 3.0, "Который час? Двенадцать Торопишься?")
        seg_words = words(
            ("Который", 0.1, 0.5),
            ("час?", 0.6, 1.0),
            ("Двенадцать", 1.45, 1.95),
            ("Торопишься?", 2.4, 2.8),
        )
        segments, labels = split_by_speaker([seg], [seg_words], TURNS)
        self.assertEqual([s.text for s in segments], ["Который час?", "Двенадцать", "Торопишься?"])
        self.assertEqual(labels, ["A", "B", "A"])

    def test_turn_dashes_dropped_inside_one_speaker(self):
        seg = Segment(2.0, 5.0, "— Угу. — Угу. Это — дом.")
        seg_words = words(
            ("—", 2.1, 2.2),
            ("Угу.", 2.2, 2.5),
            ("—", 2.6, 2.7),
            ("Угу.", 2.7, 3.0),
            ("Это", 3.1, 3.3),
            ("—", 3.3, 3.4),
            ("дом.", 3.4, 3.8),
        )
        segments, labels = split_by_speaker([seg], [seg_words], TURNS)
        self.assertEqual([s.text for s in segments], ["Угу. Угу. Это — дом."])
        self.assertEqual(labels, ["A"])

    def test_segment_without_words_is_labelled_whole(self):
        seg = Segment(1.4, 2.0, "Да.")
        segments, labels = split_by_speaker([seg], [[]], TURNS)
        self.assertEqual(segments, [seg])
        self.assertEqual(labels, ["B"])

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            split_by_speaker([Segment(0, 1, "a")], [], TURNS)

    def test_render_uses_given_labels(self):
        segments = [Segment(0.0, 1.0, "Привет."), Segment(1.0, 2.0, "Здравствуйте.")]
        out = render_with_speakers(segments, TURNS, ["Психолог", "Клиент"], raw_labels=["A", "B"])
        self.assertEqual(out.speakers, ["Психолог", "Клиент"])
        self.assertIn("Клиент: Здравствуйте.", out.plain)


if __name__ == "__main__":
    unittest.main()
