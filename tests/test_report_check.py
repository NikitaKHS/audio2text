"""Сверка документа с записью: пропущенные реплики, чужие цитаты, числа и имена."""

import tempfile
import unittest
from pathlib import Path

from a2t_lib.report_check import check_report, read_report
from a2t_lib.transcript_io import Entry

ENTRIES = [
    Entry(0, None, "Добрый день. Расскажите, как прошло лето?", "Ведущий"),
    Entry(5, None, "Мы ездили на озеро, жили в палатке почти 10 дней.", "Гость"),
    Entry(12, None, "А что запомнилось больше всего?", "Ведущий"),
    Entry(15, None, "Как брат Матвей поймал огромную щуку и отпустил обратно.", "Гость"),
    Entry(25, None, "Угу, понятно.", "Гость"),
]


class ReportTests(unittest.TestCase):
    def test_everything_supported(self):
        report = (
            "Гость рассказал, что летом ездили на озеро и жили в палатке 10 дней. "
            "Запомнилось, «как брат Матвей поймал огромную щуку» и отпустил её обратно."
        )
        check = check_report(ENTRIES, report)
        self.assertEqual(
            (check.missing, check.quotes, check.numbers, check.names), ([], [], [], [])
        )

    def test_missing_reply_is_found_and_host_is_skipped(self):
        check = check_report(ENTRIES, "Гость ездил на озеро и жил в палатке 10 дней.")
        self.assertEqual([m.index for m in check.missing], [3])
        only_host = check_report(ENTRIES, "Пусто.", speakers=["Ведущий"])
        self.assertEqual({ENTRIES[m.index].speaker for m in only_host.missing}, {"Ведущий"})

    def test_invented_quote_number_and_name(self):
        report = (
            "По словам гостя, «мы построили большой плот из сосновых брёвен». "
            "Поездка заняла 14 дней, с ними был Арсений."
        )
        check = check_report(ENTRIES, report)
        self.assertEqual(len(check.quotes), 1)
        self.assertIn("плот", check.quotes[0].absent)
        self.assertEqual(check.numbers, ["14"])
        self.assertEqual(check.names, ["Арсений"])

    def test_docx_with_table_is_read(self):
        from docx import Document

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.docx"
            doc = Document()
            doc.add_paragraph("Абзац")
            doc.add_table(1, 1).cell(0, 0).text = "Ячейка"
            doc.save(str(path))
            self.assertEqual(read_report(path), "Абзац\nЯчейка")


if __name__ == "__main__":
    unittest.main()
