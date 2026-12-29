"""Правка расшифровки операциями: всё или ничего, копии, отмена, подсказки."""

import tempfile
import unittest
from pathlib import Path

from a2t_lib import document
from a2t_lib.diarize import SpeakerTurn
from a2t_lib.document import DocumentError, apply_edits, edit_document, open_document
from a2t_lib.hypotheses import RunData, data_path, save_data, spread_words

SPEAKERS = """# Высокоточный транскрипт | встреча.m4a | v3_e2e_rnnt

[00:00:01] Ведущий: Добрый день. Как прошла неделя?

[00:00:05] Гость: Хорошо. Ездили на дачу. А вы как?

[00:00:12] Ведущий: Тоже неплохо.

[00:00:15] Гость: Мы посадили яблоню и сливу.
"""
SEGMENTS = """# Транскрипт | лекция.m4a

[00:00:01.000 -> 00:00:04.000] Первая фраза лекции.

[00:00:04.500 -> 00:00:09.000] Вторая фраза длиннее первой фразы.
"""


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.txt = self.dir / "встреча_high_accuracy.txt"
        self.txt.write_text(SPEAKERS, encoding="utf-8", newline="\n")
        (self.dir / "встреча_high_accuracy_plain.txt").write_text("x\n", encoding="utf-8")
        (self.dir / "встреча_high_accuracy.srt").write_text("x\n", encoding="utf-8")

    def edit(self, *edits, path=None, **kwargs):
        path = path or self.txt
        revision = open_document(path).revision
        return edit_document(path, list(edits), revision=revision, **kwargs)

    def texts(self):
        return [e.text for e in open_document(self.txt).entries]


class OpenTests(Case):
    def test_transcript_is_found_by_audio_and_by_folder(self):
        audio = self.dir / "встреча.m4a"
        audio.write_bytes(b"x")
        self.assertEqual(document.resolve_transcript(audio), self.txt.resolve())
        self.assertEqual(document.resolve_transcript(self.dir), self.txt.resolve())
        self.assertEqual(document.find_audio(open_document(self.txt)), audio.resolve())

    def test_service_and_missing_files_are_explained(self):
        with self.assertRaisesRegex(DocumentError, "служебный"):
            document.resolve_transcript(self.dir / "встреча_high_accuracy_plain.txt")
        with self.assertRaisesRegex(DocumentError, "не найден"):
            document.resolve_transcript(self.dir / "нет.txt")
        other = self.dir / "заметки.txt"
        other.write_text("просто текст", encoding="utf-8")
        with self.assertRaisesRegex(DocumentError, "нет реплик"):
            open_document(other)

    def test_find_transcripts_skips_history_and_notes(self):
        (self.dir / "заметки.txt").write_text("просто текст", encoding="utf-8")
        self.edit({"op": "text", "n": 3, "text": "Тоже хорошо."})
        self.assertEqual(document.find_transcripts(self.dir), [self.txt])

    def test_time_and_numbers(self):
        self.assertEqual(document.parse_time("00:12:34.5"), 754.5)
        self.assertEqual(document.parse_time("12:34"), 754)
        self.assertEqual(document.parse_time(7), 7.0)
        with self.assertRaises(DocumentError):
            document.parse_time("полдень")
        self.assertEqual(document.parse_numbers("2-3,1", 4), [1, 2, 0])
        self.assertEqual(document.parse_numbers([1, 4], 4), [0, 3])
        with self.assertRaisesRegex(DocumentError, "1–4"):
            document.parse_numbers(9, 4)


class EditTests(Case):
    def test_batch_uses_original_numbers_and_rewrites_all_files(self):
        edited, result, _ = self.edit(
            {"op": "delete", "n": 1},
            {"op": "replace", "n": 4, "find": "яблоню", "replace": "грушу"},
            {"op": "insert", "after": 2, "time": "00:00:11", "speaker": "Гость", "text": "Да."},
        )
        self.assertEqual(
            self.texts(),
            [
                "Хорошо. Ездили на дачу. А вы как?",
                "Да.",
                "Тоже неплохо.",
                "Мы посадили грушу и сливу.",
            ],
        )
        self.assertTrue(result.renumbered)
        self.assertEqual(result.changed, [1, 3])
        plain = (self.dir / "встреча_high_accuracy_plain.txt").read_text("utf-8")
        self.assertIn("Гость: Да.", plain)
        self.assertIn("грушу", (self.dir / "встреча_high_accuracy.srt").read_text("utf-8"))
        self.assertTrue(self.txt.read_text("utf-8").startswith("# Высокоточный"))
        self.assertNotEqual(edited.revision, "")

    def test_split_gives_words_to_another_speaker_with_time(self):
        self.edit({"op": "split", "n": 2, "at": "А вы как?", "speaker": "Ведущий"})
        entries = open_document(self.txt).entries
        self.assertEqual(entries[1].text, "Хорошо. Ездили на дачу.")
        self.assertEqual((entries[2].speaker, entries[2].text), ("Ведущий", "А вы как?"))
        self.assertTrue(5 < entries[2].start < 12)

    def test_split_uses_word_times_of_the_model(self):
        words = [["Хорошо.", 5.0, 5.5], ["Ездили", 5.6, 5.9], ["на", 5.9, 6.0]]
        words += [["дачу.", 6.0, 6.4], ["А", 10.0, 10.1], ["вы", 10.1, 10.3], ["как?", 10.3, 11.0]]
        chunk = {"start": 5.0, "end": 11.0, "final": "", "words": words}
        save_data(data_path(self.txt), RunData(models={}, chunks=[chunk]))
        self.edit({"op": "split", "n": 2, "at": "А вы как?", "speaker": "Ведущий"})
        self.assertEqual(open_document(self.txt).entries[2].start, 10.0)

    def test_one_error_cancels_everything(self):
        before = self.txt.read_bytes()
        with self.assertRaisesRegex(DocumentError, "правка 2: .*не найдено"):
            self.edit(
                {"op": "text", "n": 1, "text": "Новый текст"},
                {"op": "replace", "n": 2, "find": "в горы", "replace": "к морю"},
            )
        self.assertEqual(self.txt.read_bytes(), before)
        self.assertFalse((self.dir / ".history").exists())

    def test_ambiguous_replace_must_be_explicit(self):
        self.edit({"op": "text", "n": 1, "text": "да да нет"})
        with self.assertRaisesRegex(DocumentError, "встречается 2"):
            self.edit({"op": "replace", "n": 1, "find": "да", "replace": "Да"})
        self.edit({"op": "replace", "n": 1, "find": "да", "replace": "Да", "all": True})
        self.assertEqual(self.texts()[0], "Да Да нет")

    def test_merge_and_speaker_and_rename(self):
        self.edit(
            {"op": "merge", "n": "3-4"},
            {"op": "speaker", "n": 1, "speaker": "Гость"},
        )
        entries = open_document(self.txt).entries
        self.assertEqual(entries[2].text, "Тоже неплохо. Мы посадили яблоню и сливу.")
        self.edit({"op": "rename", "speaker": "Гость", "to": "Анна", "since": "00:00:04"})
        self.assertEqual(
            [e.speaker for e in open_document(self.txt).entries], ["Гость", "Анна", "Ведущий"]
        )
        with self.assertRaisesRegex(DocumentError, "есть: Гость, Анна, Ведущий"):
            self.edit({"op": "rename", "speaker": "Пётр", "to": "Анна"})

    def test_insert_before_first_and_time_order(self):
        self.edit(
            {"op": "insert", "after": 0, "time": 0, "speaker": "Гость", "text": "Здравствуйте."}
        )
        self.assertEqual(self.texts()[0], "Здравствуйте.")
        with self.assertRaisesRegex(DocumentError, "Время идёт назад"):
            self.edit(
                {"op": "insert", "after": 1, "time": "1:00", "speaker": "Гость", "text": "Ой."}
            )

    def test_bad_shape_is_explained(self):
        cases = (
            ({"op": "fix"}, "неизвестная операция"),
            ({"op": "text", "n": 1}, "не хватает полей text"),
            ({"op": "delete", "n": 1, "why": "x"}, "лишние поля why"),
            ({"op": "text", "n": 1, "text": " "}, "пустой текст"),
            ({"op": "merge", "n": "1,3"}, "подряд"),
            ("delete 1", "объектом"),
        )
        for edit, message in cases:
            with self.subTest(edit=edit), self.assertRaisesRegex(DocumentError, message):
                self.edit(edit)
        with self.assertRaisesRegex(DocumentError, "ни одной реплики"):
            self.edit({"op": "delete", "n": "1-4"})

    def test_old_revision_is_rejected(self):
        old = open_document(self.txt).revision
        self.edit({"op": "text", "n": 1, "text": "Привет."})
        with self.assertRaisesRegex(DocumentError, "устарела"):
            edit_document(self.txt, [{"op": "delete", "n": 1}], revision=old)

    def test_dry_run_changes_nothing(self):
        before = self.txt.read_bytes()
        edited, _, _ = self.edit({"op": "delete", "n": 1}, dry_run=True)
        self.assertEqual(len(edited.entries), 3)
        self.assertEqual(self.txt.read_bytes(), before)

    def test_undo_restores_step_by_step(self):
        original = self.txt.read_bytes()
        self.edit({"op": "text", "n": 1, "text": "Раз."})
        first = self.txt.read_bytes()
        self.edit({"op": "text", "n": 1, "text": "Два."})
        document.undo(self.txt)
        self.assertEqual(self.txt.read_bytes(), first)
        document.undo(self.txt)
        self.assertEqual(self.txt.read_bytes(), original)
        with self.assertRaisesRegex(DocumentError, "нет сохранённых копий"):
            document.undo(self.txt)

    def test_segments_keep_ranges(self):
        path = self.dir / "лекция_final.txt"
        path.write_text(SEGMENTS, encoding="utf-8", newline="\n")
        self.edit({"op": "split", "n": 2, "at": "длиннее"}, path=path)
        entries = open_document(path).entries
        self.assertEqual(entries[1].end, entries[2].start)
        self.assertEqual(entries[2].end, 9.0)
        with self.assertRaisesRegex(DocumentError, "нет ролей"):
            self.edit({"op": "speaker", "n": 1, "speaker": "Лектор"}, path=path)


def chunk(start, end, final, verify=None, third=None):
    return {
        "start": start,
        "end": end,
        "primary": final,
        "verify": verify or final,
        "third": third or final,
        "final": final,
        "words": [[w.text, w.start, w.end] for w in spread_words(final, start, end)],
    }


class ModelDataTests(Case):
    def setUp(self):
        super().setUp()
        chunks = [
            chunk(1, 5, "Добрый день. Как прошла неделя?"),
            chunk(
                5,
                12,
                "Хорошо. Ездили на дачу. А вы как?",
                "хорошо ездили на реку а вы как",
                "Хорошо, ездили на реку. А вы как?",
            ),
            chunk(12, 15, "Тоже неплохо."),
            chunk(15, 19, "Мы посадили яблоню и сливу."),
        ]
        models = {"primary": "v3_e2e_rnnt", "verify": "v3_e2e_ctc", "third": "v4_rnnt"}
        turns = [SpeakerTurn(0, 5, "SPEAKER_00")]
        save_data(data_path(self.txt), RunData(models=models, chunks=chunks, turns=turns))

    def test_view_shows_disputes_inline(self):
        doc = open_document(self.txt)
        shown = document.view(doc, range(4), only="disputed")
        self.assertEqual(shown.shown, 1)
        self.assertIn("{дачу.|C3 R4: реку", shown.lines[0])
        self.assertTrue(shown.lines[0].startswith("2 00:00:05 Гость:"))
        self.assertIn("C3 = GigaAM-v3 CTC", document.legend(doc))

    def test_view_pages_by_size(self):
        doc = open_document(self.txt)
        page = document.view(doc, range(4), max_chars=60)
        self.assertEqual((page.first, page.last, page.next), (1, 1, 2))

    def test_words_nobody_heard_are_reported(self):
        _, _, unheard = self.edit(
            {"op": "replace", "n": 2, "find": "на дачу", "replace": "на реку вдвоём"}
        )
        self.assertEqual(unheard, {1: ["вдвоём."]})
        _, _, unheard = self.edit(
            {"op": "replace", "n": 2, "find": "вдвоём", "replace": "[неразборчиво]"}
        )
        self.assertEqual(unheard, {})


class ApplyTests(Case):
    def test_operations_follow_each_other_inside_one_reply(self):
        doc = open_document(self.txt)
        result = apply_edits(
            doc,
            [
                {"op": "split", "n": 2, "at": "А вы", "speaker": "Ведущий"},
                {"op": "replace", "n": 2, "find": "А вы как?", "replace": "А вы?"},
            ],
        )
        self.assertEqual([e.text for e in result.transcript.entries][1:3], [
            "Хорошо. Ездили на дачу.",
            "А вы?",
        ])  # fmt: skip
        self.assertEqual(len(doc.entries), 4)


if __name__ == "__main__":
    unittest.main()
