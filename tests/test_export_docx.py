"""Тесты экспорта в Word."""

import tempfile
import unittest
from datetime import date
from pathlib import Path

from a2t_lib.export_docx import (
    TranscriptEntry,
    build_paragraphs,
    document_title,
    merge_entries,
    parse_transcript_text,
    save_docx,
)

PLAIN_TXT = """# Транскрипт | session.m4a | preset=safe

[00:00:01.000 -> 00:00:03.000] Здравствуйте.

[00:00:03.500 -> 00:00:06.000] Как прошла неделя?

[00:00:20.000 -> 00:00:25.000] Было тяжело: много работы.
"""

SPEAKER_TXT = """# Высокоточный транскрипт | session.m4a | v3_e2e_rnnt + v3_e2e_ctc

[00:00:01] Терапевт: Здравствуйте. Как прошла неделя?

[00:00:20] Клиент: Было тяжело: много работы.
"""


class TestParse(unittest.TestCase):
    def test_plain_format(self):
        entries = parse_transcript_text(PLAIN_TXT)
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries[0], TranscriptEntry(1.0, 3.0, "Здравствуйте.", ""))
        # Двоеточие внутри фразы не превращается в имя говорящего.
        self.assertEqual(entries[2].speaker, "")
        self.assertEqual(entries[2].text, "Было тяжело: много работы.")

    def test_speaker_format(self):
        entries = parse_transcript_text(SPEAKER_TXT)
        self.assertEqual([e.speaker for e in entries], ["Терапевт", "Клиент"])
        self.assertEqual(entries[1].text, "Было тяжело: много работы.")
        self.assertEqual(entries[1].start, 20.0)
        self.assertIsNone(entries[1].end)

    def test_crlf_and_untimed_blocks(self):
        entries = parse_transcript_text("строка без таймкода\r\n\r\nещё одна")
        self.assertEqual([e.text for e in entries], ["строка без таймкода", "ещё одна"])
        self.assertIsNone(entries[0].start)


class TestParagraphs(unittest.TestCase):
    def test_merge_by_pause(self):
        merged = merge_entries(parse_transcript_text(PLAIN_TXT))
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].text, "Здравствуйте. Как прошла неделя?")
        self.assertEqual((merged[0].start, merged[0].end), (1.0, 6.0))

    def test_no_merge_across_speakers(self):
        entries = [
            TranscriptEntry(0, 1, "Да.", "Терапевт"),
            TranscriptEntry(1.2, 2, "Нет.", "Клиент"),
        ]
        self.assertEqual(len(merge_entries(entries)), 2)

    def test_max_chars_splits(self):
        entries = [TranscriptEntry(i, i + 0.5, "слово " * 20) for i in range(10)]
        merged = merge_entries(entries, max_chars=300)
        self.assertGreater(len(merged), 1)
        self.assertTrue(all(len(e.text) < 300 for e in merged))

    def test_timestamps_toggle(self):
        entries = parse_transcript_text(SPEAKER_TXT)
        with_ts = build_paragraphs(entries, timestamps=True)
        self.assertEqual(with_ts[1].timestamp, "00:00:20")
        self.assertEqual(with_ts[1].speaker, "Клиент")
        without = build_paragraphs(entries, timestamps=False)
        self.assertEqual({p.timestamp for p in without}, {""})

    def test_title_and_path(self):
        self.assertEqual(
            document_title("Сессия 3.m4a", date(2026, 10, 20)), "Сессия 3 — 20.10.2026"
        )


class TestSaveDocx(unittest.TestCase):
    def _read(self, path: Path) -> list[str]:
        from docx import Document

        return [p.text for p in Document(str(path)).paragraphs]

    def test_document_content_with_speakers(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "session_final.txt"
            src.write_text(SPEAKER_TXT, encoding="utf-8")
            out = save_docx(
                src, Path(tmp) / "out.docx", audio_name="session.m4a", when=date(2026, 10, 20)
            )
            texts = self._read(out)
        self.assertEqual(texts[0], "session — 20.10.2026")
        self.assertEqual(texts[1], "[00:00:01] Терапевт: Здравствуйте. Как прошла неделя?")
        self.assertEqual(texts[2], "[00:00:20] Клиент: Было тяжело: много работы.")

    def test_marks_are_highlighted_and_author_is_empty(self):
        from docx import Document

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "session_final.txt"
            src.write_text("[00:00:01] Гость: Я был [неразборчиво] вчера.\n", encoding="utf-8")
            out = save_docx(
                src, Path(tmp) / "out.docx", audio_name="session.m4a", when=date(2026, 10, 20)
            )
            doc = Document(str(out))
        runs = doc.paragraphs[1].runs
        self.assertTrue(runs[0].bold)
        marked = [run.text for run in runs if run.font.highlight_color]
        self.assertEqual(marked, ["[неразборчиво]"])
        self.assertEqual(doc.core_properties.author, "")

    def test_document_without_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "session_final.txt"
            src.write_text(PLAIN_TXT, encoding="utf-8")
            out = save_docx(
                src,
                Path(tmp) / "out.docx",
                audio_name="session.m4a",
                when=date(2026, 10, 20),
                timestamps=False,
            )
            texts = self._read(out)
        self.assertEqual(
            texts[1:], ["Здравствуйте. Как прошла неделя?", "Было тяжело: много работы."]
        )


if __name__ == "__main__":
    unittest.main()
