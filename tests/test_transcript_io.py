"""Тесты разбора и сохранения транскрипта для окна проверки (без Tk и без звука)."""

import tempfile
import unittest
from pathlib import Path

from a2t_lib.diarize import SpeakerParagraph, paragraphs_to_txt
from a2t_lib.player import AudioPlayer
from a2t_lib.postprocess import Segment, segments_to_plain, segments_to_srt, segments_to_txt
from a2t_lib.transcript_io import (
    clean_text,
    flag_entries,
    guess_audio,
    load_transcript,
    parse_review_ranges,
    parse_transcript,
    render,
    save_transcript,
    transcript_files,
)

SEGMENTS = [
    Segment(0.0, 4.5, "Здравствуйте, как вы себя чувствуете?"),
    Segment(4.5, 9.25, "Честно говоря, не очень."),
    Segment(3601.0, 3605.125, "Давайте об этом поговорим."),
]
WHISPER_HEADER = "# Транскрипт | session.m4a | preset=safe\n"

WHISPER_REVIEW = """# Сегменты для ручной проверки

[00:00:04.500 -> 00:00:09.250] logprob=-0.80, no_speech=0.10
Честно говоря, не очень.
"""

GIGA_REVIEW = """# Контроль точности — session.m4a
# Основной: v3_e2e_rnnt; проверочный: v3_e2e_ctc
# Низкое согласие моделей не означает ошибку, но требует прослушивания.

[01:00:01.000 -> 01:00:05.125] согласие=71%
v3_e2e_rnnt: Давайте об этом поговорим.
v3_e2e_ctc: Давайте обэтом поговорим.
"""


class ParseTests(unittest.TestCase):
    def test_whisper_txt_round_trip_is_exact(self):
        content = segments_to_txt(SEGMENTS, WHISPER_HEADER)
        transcript = parse_transcript(content)
        self.assertEqual(len(transcript.entries), 3)
        self.assertFalse(transcript.with_speakers)
        self.assertAlmostEqual(transcript.entries[2].start, 3601.0)
        self.assertAlmostEqual(transcript.entries[2].end, 3605.125)
        self.assertEqual(render(transcript)["txt"], content)

    def test_giga_header_without_trailing_newline_round_trips(self):
        content = segments_to_txt(SEGMENTS, "# Высокоточный транскрипт | a.m4a | x + y")
        self.assertEqual(render(parse_transcript(content))["txt"], content)

    def test_speaker_txt_round_trip_and_end_from_next(self):
        paragraphs = [
            SpeakerParagraph(0.0, 9.25, "Психолог", "Здравствуйте. Как дела?"),
            SpeakerParagraph(9.25, 20.0, "Клиент", "Время: десять минут, всё нормально."),
        ]
        content = paragraphs_to_txt(paragraphs, "# Транскрипт | a.m4a")
        transcript = parse_transcript(content)
        self.assertTrue(transcript.with_speakers)
        self.assertEqual([e.speaker for e in transcript.entries], ["Психолог", "Клиент"])
        # двоеточие внутри реплики не путает говорящего
        self.assertEqual(transcript.entries[1].text, "Время: десять минут, всё нормально.")
        self.assertEqual(transcript.end_of(0), 9.0)  # format_clock округляет до секунд
        self.assertIsNone(transcript.end_of(1))
        self.assertEqual(render(transcript)["txt"], content)

    def test_crlf_and_comments_are_tolerated(self):
        content = segments_to_txt(SEGMENTS[:2], WHISPER_HEADER).replace("\n", "\r\n")
        content += "\r\n\r\n# заметка\r\n\r\nне реплика"
        transcript = parse_transcript(content)
        self.assertEqual([e.text for e in transcript.entries], [s.text for s in SEGMENTS[:2]])

    def test_clean_text_removes_line_breaks(self):
        self.assertEqual(clean_text("  раз\n\nдва\tтри "), "раз два три")


class ReviewTests(unittest.TestCase):
    def test_whisper_and_giga_review_ranges(self):
        self.assertEqual(parse_review_ranges(WHISPER_REVIEW), [(4.5, 9.25)])
        self.assertEqual(parse_review_ranges(GIGA_REVIEW), [(3601.0, 3605.125)])

    def test_flag_exact_and_ignore_touching_neighbours(self):
        transcript = parse_transcript(segments_to_txt(SEGMENTS, WHISPER_HEADER))
        ranges = parse_review_ranges(WHISPER_REVIEW) + parse_review_ranges(GIGA_REVIEW)
        self.assertEqual(flag_entries(transcript, ranges), {1, 2})

    def test_flag_paragraph_that_contains_review_segment(self):
        content = paragraphs_to_txt(
            [
                SpeakerParagraph(0.0, 3.0, "А", "Первая."),
                SpeakerParagraph(3.0, 12.0, "Б", "Вторая длинная."),
                SpeakerParagraph(12.0, 15.0, "А", "Третья."),
            ]
        )
        transcript = parse_transcript(content)
        self.assertEqual(flag_entries(transcript, [(4.5, 9.25)]), {1})


class FilesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_whisper_run(self) -> Path:
        txt = self.dir / "session_final.txt"
        txt.write_text(segments_to_txt(SEGMENTS, WHISPER_HEADER), encoding="utf-8")
        (self.dir / "session_final.srt").write_text(segments_to_srt(SEGMENTS), encoding="utf-8")
        (self.dir / "session_final_plain.txt").write_text(
            segments_to_plain(SEGMENTS), encoding="utf-8"
        )
        (self.dir / "session_review.txt").write_text(WHISPER_REVIEW, encoding="utf-8")
        return txt

    def test_sibling_files_for_both_modes(self):
        txt = self._write_whisper_run()
        files = transcript_files(txt)
        self.assertEqual(files.stem, "session")
        self.assertEqual(files.srt, self.dir / "session_final.srt")
        self.assertEqual(files.plain, self.dir / "session_final_plain.txt")
        self.assertEqual(files.review, self.dir / "session_review.txt")

        giga = self.dir / "talk_high_accuracy.txt"
        giga.write_text("", encoding="utf-8")
        (self.dir / "talk_high_accuracy_review.txt").write_text(GIGA_REVIEW, encoding="utf-8")
        files = transcript_files(giga)
        self.assertEqual(files.stem, "talk")
        self.assertIsNone(files.srt)
        self.assertEqual(files.review, self.dir / "talk_high_accuracy_review.txt")

    def test_guess_audio_prefers_hint_then_neighbour(self):
        txt = self._write_whisper_run()
        files = transcript_files(txt)
        self.assertIsNone(guess_audio(files))
        neighbour = self.dir / "session.m4a"
        neighbour.write_bytes(b"")
        self.assertEqual(guess_audio(files), neighbour)
        other_dir = self.dir / "src"
        other_dir.mkdir()
        hint = other_dir / "session.wav"
        hint.write_bytes(b"")
        unrelated = other_dir / "other.wav"
        unrelated.write_bytes(b"")
        self.assertEqual(guess_audio(files, [unrelated, hint]), hint)

    def test_load_edit_save_rewrites_all_formats(self):
        txt = self._write_whisper_run()
        transcript, files = load_transcript(txt)
        self.assertEqual(transcript.flagged, {1})
        transcript.entries[1].text = "Честно говоря,\nсовсем не очень."
        transcript.entries[0].text = "   "  # удалить реплику
        written = save_transcript(transcript, files)
        self.assertEqual(set(written), {txt, files.srt, files.plain})

        expected = [
            Segment(4.5, 9.25, "Честно говоря, совсем не очень."),
            SEGMENTS[2],
        ]
        self.assertEqual(txt.read_text(encoding="utf-8"), segments_to_txt(expected, WHISPER_HEADER))
        self.assertEqual(files.srt.read_text(encoding="utf-8"), segments_to_srt(expected))
        self.assertEqual(
            files.plain.read_text(encoding="utf-8"), segments_to_plain(expected) + "\n"
        )
        self.assertEqual([p.name for p in self.dir.glob(".*.tmp")], [])
        reloaded, _ = load_transcript(txt)
        self.assertEqual(len(reloaded.entries), 2)

    def test_save_speaker_transcript(self):
        txt = self.dir / "s_high_accuracy.txt"
        txt.write_text(
            paragraphs_to_txt(
                [
                    SpeakerParagraph(0.0, 5.0, "Психолог", "Как вы?"),
                    SpeakerParagraph(5.0, 9.0, "Клиент", "Нормально."),
                ],
                "# Высокоточный транскрипт",
            ),
            encoding="utf-8",
        )
        (self.dir / "s_high_accuracy.srt").write_text("old", encoding="utf-8")
        (self.dir / "s_high_accuracy_plain.txt").write_text("old", encoding="utf-8")
        transcript, files = load_transcript(txt)
        transcript.entries[1].text = "Хорошо."
        save_transcript(transcript, files)
        self.assertIn("[00:00:05] Клиент: Хорошо.", txt.read_text(encoding="utf-8"))
        self.assertEqual(
            files.plain.read_text(encoding="utf-8"), "Психолог: Как вы?\n\nКлиент: Хорошо.\n"
        )
        srt = files.srt.read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 --> 00:00:05,000\nПсихолог: Как вы?", srt)
        self.assertIn("2\n00:00:05,000 --> 00:00:07,000\nКлиент: Хорошо.", srt)


class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        pass

    def close(self):
        self.closed = True


class PlayerTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        self.streams: list[FakeStream] = []

        def factory(**kwargs):
            stream = FakeStream(**kwargs)
            self.streams.append(stream)
            return stream

        self.player = AudioPlayer(np.arange(100, dtype=np.int16), 10, stream_factory=factory)

    def _buffer(self, frames):
        return self.np.full((frames, 1), -1, dtype=self.np.int16)

    def test_play_from_position_and_pause_resume(self):
        self.player.play(2.0)
        self.assertTrue(self.player.playing)
        out = self._buffer(5)
        self.assertTrue(self.player.fill(out, 5))
        self.assertEqual(out[:, 0].tolist(), [20, 21, 22, 23, 24])
        self.assertAlmostEqual(self.player.position(), 2.5)
        self.assertFalse(self.player.toggle())
        self.assertTrue(self.streams[0].closed)
        self.assertTrue(self.player.toggle())  # продолжает с паузы
        self.assertEqual(len(self.streams), 2)
        self.assertAlmostEqual(self.player.position(), 2.5)

    def test_end_of_audio_pads_silence_and_restarts(self):
        self.player.play(9.8)
        out = self._buffer(5)
        self.assertFalse(self.player.fill(out, 5))
        self.assertEqual(out[:, 0].tolist(), [98, 99, 0, 0, 0])
        self.streams[0].kwargs["finished_callback"]()
        self.assertFalse(self.player.playing)
        self.player.play()  # с конца — заново с начала, новым потоком
        self.assertEqual(len(self.streams), 2)
        self.assertTrue(self.streams[0].closed)
        self.assertEqual(self.player.position(), 0)

    def test_seek_while_playing_reuses_stream(self):
        self.player.play(1.0)
        self.player.play(5.0)
        self.assertEqual(len(self.streams), 1)
        self.assertAlmostEqual(self.player.position(), 5.0)


if __name__ == "__main__":
    unittest.main()
