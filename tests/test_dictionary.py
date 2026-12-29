import json
import tempfile
import unittest
from pathlib import Path

from a2t_lib.dictionary import apply_dictionary, load_dictionary, parse_dictionary
from a2t_lib.postprocess import Segment


class TestDictionary(unittest.TestCase):
    def test_simple_mapping_is_whole_word_and_case_insensitive(self):
        items = parse_dictionary({"гештальд": "гештальт"})
        segments = [Segment(0, 2, "Гештальд и гештальдтерапия"), Segment(3, 4, "ничего")]

        out, log = apply_dictionary(segments, items)

        self.assertEqual(out[0].text, "гештальт и гештальдтерапия")
        self.assertEqual(out[1].text, "ничего")
        self.assertIn("'гештальд' → 'гештальт'", log[0])
        self.assertEqual(log[-1], "Итого по словарю: 1 замен, сработало 1 из 1")

    def test_list_format_options(self):
        items = parse_dictionary(
            {
                "replacements": [
                    {"find": "КПТ", "replace": "КПТ-терапия", "ignore_case": False},
                    {"find": "эго", "replace": "Эго", "whole_word": False},
                ]
            }
        )
        out, _ = apply_dictionary([Segment(0, 1, "кпт и КПТ, суперэго")], items)
        self.assertEqual(out[0].text, "кпт и КПТ-терапия, суперЭго")

    def test_counts_repeats_and_keeps_segment_metadata(self):
        items = parse_dictionary({"Оливер Закс": "Оливер Сакс"})
        segment = Segment(1.5, 3.0, "оливер закс, снова Оливер Закс", -0.2, 0.1)

        out, log = apply_dictionary([segment], items)

        self.assertEqual(out[0].text, "Оливер Сакс, снова Оливер Сакс")
        self.assertEqual((out[0].avg_logprob, out[0].no_speech_prob), (-0.2, 0.1))
        self.assertIn("×2", log[0])

    def test_replacement_with_backslash_is_literal(self):
        out, _ = apply_dictionary([Segment(0, 1, "путь")], parse_dictionary({"путь": r"C:\1"}))
        self.assertEqual(out[0].text, r"C:\1")

    def test_identity_replacement_is_not_logged(self):
        out, log = apply_dictionary([Segment(0, 1, "Фрейд")], parse_dictionary({"Фрейд": "Фрейд"}))
        self.assertEqual(out[0].text, "Фрейд")
        self.assertEqual(len(log), 1)

    def test_empty_dictionary_is_noop(self):
        segments = [Segment(0, 1, "текст")]
        self.assertEqual(apply_dictionary(segments, []), (segments, []))
        self.assertEqual(load_dictionary(None), [])

    def test_invalid_files_raise_value_error(self):
        with self.assertRaises(ValueError):
            parse_dictionary([{"find": "x"}])
        with self.assertRaises(ValueError):
            parse_dictionary("строка")
        with self.assertRaises(ValueError):
            parse_dictionary({"a": 1})
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{oops", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dictionary(bad)

    def test_load_accepts_utf8_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dict.json"
            path.write_text(json.dumps({"а": "б"}), encoding="utf-8-sig")
            self.assertEqual(len(load_dictionary(path)), 1)


if __name__ == "__main__":
    unittest.main()
