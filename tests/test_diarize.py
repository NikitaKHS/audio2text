"""Тесты разметки сегментов по говорящим (без модели)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from a2t_lib.config import TranscribeConfig
from a2t_lib.diarize import (
    UNKNOWN_SPEAKER,
    DiarizationOptions,
    SpeakerParagraph,
    SpeakerTurn,
    annotation_to_turns,
    apply_diarization,
    assign_speakers,
    format_clock,
    label_segments,
    merge_speaker_segments,
    paragraphs_to_plain,
    paragraphs_to_txt,
    render_with_speakers,
    speaker_display_names,
    speaker_segments_to_srt,
    stray_speaker_merges,
)
from a2t_lib.engine import transcribe_file
from a2t_lib.postprocess import Segment

TURNS = [
    SpeakerTurn(0.0, 4.0, "SPEAKER_01"),
    SpeakerTurn(4.0, 9.0, "SPEAKER_00"),
    SpeakerTurn(9.5, 12.0, "SPEAKER_01"),
]


class TestAssignSpeakers(unittest.TestCase):
    def test_max_overlap_wins(self):
        segments = [
            Segment(0.5, 3.5, "a"),
            # 1 с у SPEAKER_01, 4 с у SPEAKER_00
            Segment(3.0, 8.0, "b"),
            Segment(10.0, 11.0, "c"),
        ]
        self.assertEqual(
            assign_speakers(segments, TURNS), ["SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]
        )

    def test_overlap_is_summed_per_speaker(self):
        turns = [
            SpeakerTurn(0.0, 1.0, "A"),
            SpeakerTurn(1.0, 2.5, "B"),
            SpeakerTurn(2.5, 4.0, "A"),
        ]
        # A: 1.0 + 1.5 = 2.5 с, B: 1.5 с
        self.assertEqual(assign_speakers([Segment(0.0, 4.0, "x")], turns), ["A"])

    def test_tie_goes_to_earlier_speaker(self):
        turns = [SpeakerTurn(0.0, 1.0, "A"), SpeakerTurn(1.0, 2.0, "B")]
        self.assertEqual(assign_speakers([Segment(0.0, 2.0, "x")], turns), ["A"])

    def test_unsorted_turns(self):
        self.assertEqual(
            assign_speakers([Segment(10.0, 11.0, "c")], list(reversed(TURNS))), ["SPEAKER_01"]
        )

    def test_no_overlap_uses_nearest_turn_within_gap(self):
        segments = [Segment(9.3, 9.4, "в паузе"), Segment(13.0, 13.5, "после")]
        self.assertEqual(assign_speakers(segments, TURNS), ["SPEAKER_01", "SPEAKER_01"])

    def test_no_overlap_far_away_is_none(self):
        self.assertEqual(assign_speakers([Segment(30.0, 31.0, "x")], TURNS), [None])
        self.assertEqual(assign_speakers([Segment(0.0, 1.0, "x")], []), [None])

    def test_touching_boundary_is_not_overlap(self):
        turns = [SpeakerTurn(0.0, 2.0, "A"), SpeakerTurn(2.0, 5.0, "B")]
        self.assertEqual(assign_speakers([Segment(2.0, 3.0, "x")], turns), ["B"])


class TestSpeakerNames(unittest.TestCase):
    def test_numbered_by_first_appearance(self):
        names = speaker_display_names(["SPEAKER_01", None, "SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(names, {"SPEAKER_01": "Спикер 1", "SPEAKER_00": "Спикер 2"})

    def test_custom_names_and_blank_fallback(self):
        names = speaker_display_names(["B", "A", "C"], ["Психолог", "  ", "лишнее"])
        self.assertEqual(names, {"B": "Психолог", "A": "Спикер 2", "C": "лишнее"})

    def test_label_segments_unknown(self):
        segments = [Segment(0.5, 1.0, "a"), Segment(50.0, 51.0, "b")]
        self.assertEqual(
            label_segments(segments, TURNS, ["Психолог", "Клиент"]),
            ["Психолог", UNKNOWN_SPEAKER],
        )


class TestMerge(unittest.TestCase):
    def test_merges_consecutive_same_speaker(self):
        segments = [
            Segment(0.0, 2.0, "Здравствуйте."),
            Segment(2.0, 3.5, " Как вы? "),
            Segment(4.0, 6.0, "Хорошо."),
            Segment(6.0, 7.0, ""),
            Segment(7.0, 8.0, "Спасибо."),
            Segment(9.0, 10.0, "Начнём."),
        ]
        speakers = ["П", "П", "К", "П", "К", "П"]
        self.assertEqual(
            merge_speaker_segments(segments, speakers),
            [
                SpeakerParagraph(0.0, 3.5, "П", "Здравствуйте. Как вы?"),
                # пустой сегмент другого говорящего не разрывает реплику
                SpeakerParagraph(4.0, 8.0, "К", "Хорошо. Спасибо."),
                SpeakerParagraph(9.0, 10.0, "П", "Начнём."),
            ],
        )

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            merge_speaker_segments([Segment(0, 1, "a")], [])


class TestFormatting(unittest.TestCase):
    def test_format_clock(self):
        self.assertEqual(format_clock(62.9), "00:01:02")
        self.assertEqual(format_clock(3725.0), "01:02:05")
        self.assertEqual(format_clock(-1.0), "00:00:00")

    def test_txt_and_plain(self):
        paragraphs = [
            SpeakerParagraph(62.0, 65.0, "Спикер 1", "текст"),
            SpeakerParagraph(66.0, 70.0, "Спикер 2", "ответ"),
        ]
        self.assertEqual(
            paragraphs_to_txt(paragraphs, "# H"),
            "# H\n\n[00:01:02] Спикер 1: текст\n\n[00:01:06] Спикер 2: ответ\n",
        )
        self.assertEqual(paragraphs_to_plain(paragraphs), "Спикер 1: текст\n\nСпикер 2: ответ\n")

    def test_srt_has_speaker_prefix(self):
        srt = speaker_segments_to_srt(
            [Segment(0.0, 1.5, "Привет"), Segment(2.0, 3.0, "Да")], ["Психолог", "Клиент"]
        )
        self.assertEqual(
            srt,
            "1\n00:00:00,000 --> 00:00:01,500\nПсихолог: Привет\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nКлиент: Да\n",
        )

    def test_render_with_speakers(self):
        segments = [Segment(0.5, 2.0, "Как вы?"), Segment(2.0, 3.5, "Ок?"), Segment(5, 8, "Да")]
        out = render_with_speakers(segments, TURNS, ["Психолог", "Клиент"])
        self.assertEqual(out.speakers, ["Психолог", "Психолог", "Клиент"])
        self.assertIn("[00:00:00] Психолог: Как вы? Ок?", out.txt)
        self.assertIn("[00:00:05] Клиент: Да", out.txt)
        self.assertEqual(out.srt.count("Психолог:"), 2)


class FakeAnnotation:
    def __init__(self, rows):
        self.rows = rows

    def itertracks(self, yield_label=False):
        assert yield_label
        for start, end, label in self.rows:
            yield MagicMock(start=start, end=end), "_", label


class TestAnnotation(unittest.TestCase):
    def test_annotation_to_turns_sorted_and_skips_empty(self):
        ann = FakeAnnotation([(5.0, 6.0, "B"), (0.0, 2.0, "A"), (3.0, 3.0, "A")])
        self.assertEqual(
            annotation_to_turns(ann), [SpeakerTurn(0.0, 2.0, "A"), SpeakerTurn(5.0, 6.0, "B")]
        )


class TestStraySpeakers(unittest.TestCase):
    # Сходство отпечатков: A–C ≈ 0,99, B–C ≈ 0,14.
    EMB = {"A": [1.0, 0.0], "B": [0.0, 1.0], "C": [0.7, 0.1]}

    def test_small_similar_fragment_is_merged(self):
        durations = {"A": 60.0, "B": 34.0, "C": 6.0}
        self.assertEqual(stray_speaker_merges(durations, self.EMB), {"C": "A"})

    def test_small_distinct_third_speaker_is_kept(self):
        # Родитель говорит мало, но голос другой — это отдельный человек.
        emb = {"A": [1.0, 0.0], "B": [0.0, 1.0], "C": [-0.7, -0.7]}
        self.assertEqual(stray_speaker_merges({"A": 60.0, "B": 31.0, "C": 9.0}, emb), {})

    def test_large_similar_speaker_is_kept(self):
        # Подросток и психолог похожи по голосу, но оба говорят много.
        self.assertEqual(stray_speaker_merges({"A": 40.0, "B": 25.0, "C": 35.0}, self.EMB), {})

    def test_two_speakers_never_merged(self):
        self.assertEqual(stray_speaker_merges({"A": 95.0, "C": 5.0}, self.EMB), {})

    def test_missing_embeddings_keep_labels(self):
        self.assertEqual(stray_speaker_merges({"A": 60.0, "B": 34.0, "C": 6.0}, {}), {})


class TestApplyDiarization(unittest.TestCase):
    segments = [Segment(0.5, 2.0, "a")]

    def test_disabled_returns_none(self):
        self.assertIsNone(apply_diarization(Path("x.wav"), self.segments, None))
        options = DiarizationOptions(enabled=False)
        self.assertIsNone(apply_diarization(Path("x.wav"), self.segments, options))

    def test_failure_is_logged_not_raised(self):
        logs: list[str] = []
        with patch("a2t_lib.diarize.diarize_audio", side_effect=RuntimeError("нет модели")):
            result = apply_diarization(
                Path("x.wav"), self.segments, DiarizationOptions(enabled=True), log=logs.append
            )
        self.assertIsNone(result)
        self.assertTrue(any("нет модели" in line for line in logs))

    def test_cancel_propagates(self):
        with patch("a2t_lib.diarize.diarize_audio", side_effect=InterruptedError()):
            with self.assertRaises(InterruptedError):
                apply_diarization(Path("x.wav"), self.segments, DiarizationOptions(enabled=True))


class TestEngineHook(unittest.TestCase):
    def test_transcribe_file_writes_speakers(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "session.wav"
            audio.write_bytes(b"RIFF fake audio")
            model = MagicMock()
            seg = MagicMock
            model.transcribe.return_value = (
                [
                    seg(start=0.5, end=2.0, text="Как вы?", avg_logprob=-0.2, no_speech_prob=0.1),
                    seg(start=2.0, end=3.5, text="Как неделя?", avg_logprob=-0.2, no_speech_prob=0),
                    seg(start=5.0, end=8.0, text="Хорошо.", avg_logprob=-0.2, no_speech_prob=0.1),
                ],
                MagicMock(duration=12.0, language="ru", language_probability=0.99),
            )
            cfg = TranscribeConfig.from_preset(audio, preset="safe")
            options = DiarizationOptions(enabled=True, speaker_names=("Психолог", "Клиент"))
            with patch("a2t_lib.diarize.diarize_audio", return_value=TURNS):
                paths = transcribe_file(cfg, model=model, log=lambda _m: None, diarization=options)
            final = paths["final_txt"].read_text(encoding="utf-8")
            self.assertIn("[00:00:00] Психолог: Как вы? Как неделя?", final)
            self.assertIn("[00:00:05] Клиент: Хорошо.", final)
            self.assertIn("Клиент: Хорошо.", paths["final_srt"].read_text(encoding="utf-8"))
            self.assertIn("Психолог:", paths["final_plain"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
