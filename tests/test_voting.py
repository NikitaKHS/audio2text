"""Голосование «2 из 3», перенос таймкодов и разбор ответа LLM-сверки."""

import unittest

from a2t_lib.arbiter import build_prompt, parse_choice
from a2t_lib.diarize import TimedWord
from a2t_lib.voting import retarget_words, vote_text


def _timed(text: str) -> tuple[TimedWord, ...]:
    return tuple(TimedWord(t, i * 1.0, i * 1.0 + 0.8) for i, t in enumerate(text.split()))


class TestVote(unittest.TestCase):
    def test_two_models_agreeing_override_primary(self):
        result = vote_text(
            "Я иногда гуляла по утрам.",
            "я иногда гуляю по утрам",
            "Я иногда гуляю по утрам.",
        )
        self.assertEqual(result.text, "Я иногда гуляю по утрам.")
        self.assertEqual(result.changes, (("гуляла", "гуляю"),))

    def test_single_dissent_does_not_change_text(self):
        primary = "Там было тепло, вот и всё."
        self.assertEqual(
            vote_text(primary, "там было тепло вот и все", "Там было светло, вот и всё.").text,
            primary,
        )
        # Обе против, но не согласны между собой — тоже не трогаем.
        self.assertEqual(
            vote_text(primary, "там было темно вот и все", "Там было светло, вот и всё.").text,
            primary,
        )

    def test_insertion_and_deletion_by_consensus(self):
        inserted = vote_text(
            "Поездка на дачу устала.",
            "поездка на дачу я устала",
            "Поездка на дачу. Я устала.",
        )
        self.assertEqual(inserted.text, "Поездка на дачу я устала.")
        deleted = vote_text("Ну ну вот так.", "ну вот так", "Ну, вот так.")
        self.assertEqual(len(deleted.changes), 1)
        self.assertEqual(deleted.text.casefold().replace(".", ""), "ну вот так")

    def test_dialogue_dashes_survive_voting(self):
        result = vote_text("— Да. — Нет, не купили.", "да нет не купила", "Да. Нет, не купила.")
        self.assertTrue(result.text.startswith("— Да. — "))
        self.assertTrue(result.text.endswith("купила."))

    def test_no_third_hypothesis_keeps_primary(self):
        self.assertEqual(vote_text("Один два.", "один три", "").text, "Один два.")

    def test_tie_keeps_the_primary_text(self):
        primary, other = "Мы едем на рынок.", "мы ездим на рынок"
        self.assertEqual(vote_text(primary, primary, other, other).text, primary)

    def test_majority_of_four_changes_the_text(self):
        primary, other = "Мы едем на рынок.", "мы ездим на рынок"
        # Третья проверочная услышала что-то своё: за основу она не голосует.
        result = vote_text(primary, "мы поедем на рынок", other, other)
        self.assertEqual(result.text, "Мы ездим на рынок.")
        self.assertEqual(vote_text(primary, other, other, other).text, "Мы ездим на рынок.")

    def test_every_place_is_counted_separately(self):
        # За «пять» двое против двоих, за удаление «четыре» все трое.
        result = vote_text("раз два три четыре", "раз пять три", "раз пять три", "раз два три")
        self.assertEqual(result.text, "раз два три")

    def test_silent_model_does_not_vote_for_deleting(self):
        self.assertEqual(vote_text("Да, конечно.", "", "", "да конечно").text, "Да, конечно.")


class TestRetarget(unittest.TestCase):
    def test_equal_words_keep_their_bounds(self):
        words = _timed("— Я иногда гуляла.")
        out = retarget_words(words, "— Я иногда гуляю.")
        self.assertEqual([w.text for w in out], ["—", "Я", "иногда", "гуляю."])
        self.assertEqual([(w.start, w.end) for w in out[:3]], [(w.start, w.end) for w in words[:3]])
        self.assertEqual((out[3].start, out[3].end), (words[3].start, words[3].end))

    def test_inserted_words_go_into_gap_and_have_length(self):
        words = (TimedWord("Поездка", 0.0, 0.5), TimedWord("устала.", 2.0, 2.6))
        out = retarget_words(words, "Поездка. Я устала.")
        self.assertEqual(out[1].text, "Я")
        self.assertGreaterEqual(out[1].start, 0.5)
        self.assertLessEqual(out[1].end, 2.0)
        self.assertGreater(out[1].end, out[1].start)
        # Нет паузы — вставка всё равно получает ненулевую длину.
        tight = retarget_words((TimedWord("а", 0.0, 1.0), TimedWord("б", 1.0, 2.0)), "а х б")
        self.assertGreater(tight[1].end, tight[1].start)

    def test_empty_inputs(self):
        self.assertEqual(retarget_words((), "текст"), ())
        self.assertEqual(retarget_words(_timed("а б"), ""), ())


class TestArbiterParsing(unittest.TestCase):
    def test_parse_latin_cyrillic_and_noise(self):
        self.assertEqual(parse_choice("B", 3), 1)
        self.assertEqual(parse_choice(" c.", 3), 2)
        self.assertEqual(parse_choice("В", 3), 1)  # кириллическая «В»
        self.assertEqual(parse_choice("Ответ: A", 3), 0)
        self.assertIsNone(parse_choice("Ответ", 3))
        self.assertIsNone(parse_choice("C", 2))

    def test_prompt_lists_variants_and_context(self):
        prompt = build_prompt(["раз", "два"], ["до"], ["после"])
        self.assertIn("A: раз", prompt)
        self.assertIn("B: два", prompt)
        self.assertIn("Перед фрагментом:\nдо", prompt)
        self.assertTrue(prompt.endswith("Ответ (одна буква):"))


if __name__ == "__main__":
    unittest.main()
