"""Данные прогона: время слов у каждой модели, расхождения и потерянные реплики."""

import tempfile
import unittest
from pathlib import Path

from a2t_lib.diarize import SpeakerTurn, TimedWord
from a2t_lib.hypotheses import (
    RunData,
    Stream,
    build_data,
    data_path,
    final_stream,
    find_variants,
    inline_variants,
    load_data,
    lost_phrases,
    model_streams,
    save_data,
    short_tags,
    spread_words,
)


def chunk(start, end, final, *, primary=None, verify="", third="", words=True):
    return {
        "start": start,
        "end": end,
        "primary": final if primary is None else primary,
        "verify": verify,
        "third": third,
        "final": final,
        "flagged": False,
        "words": [[w.text, w.start, w.end] for w in spread_words(final, start, end)]
        if words
        else [],
    }


MODELS = {"primary": "v3_e2e_rnnt", "verify": "v3_e2e_ctc", "third": "multilingual_v2_rnnt"}


def run_data(*chunks, **kwargs) -> RunData:
    return RunData(audio="a.m4a", models=dict(MODELS), chunks=list(chunks), **kwargs)


class FileTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = data_path(Path(tmp) / "сессия_high_accuracy.txt")
            self.assertEqual(path.name, "сессия_high_accuracy.data.json")
            data = build_data(
                Path("D:/x/сессия.m4a"),
                models={**MODELS, "arbiter": ""},
                chunks=[chunk(0, 2, "Привет вам")],
                turns=[SpeakerTurn(0, 2, "SPEAKER_00")],
                diarizer="nemotron",
            )
            save_data(path, data)
            loaded = load_data(path)
        self.assertEqual(loaded.audio, "сессия.m4a")
        self.assertNotIn("arbiter", loaded.models)
        self.assertEqual(loaded.turns, data.turns)
        self.assertEqual(loaded.chunks, data.chunks)

    def test_missing_or_foreign_file_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.data.json"
            self.assertIsNone(load_data(path))
            path.write_text('{"schema": 99}', encoding="utf-8")
            self.assertIsNone(load_data(path))
            path.write_text("[1, 2", encoding="utf-8")
            self.assertIsNone(load_data(path))


class StreamTests(unittest.TestCase):
    def test_spread_fills_the_span_in_order(self):
        words = spread_words("раз два три", 10.0, 13.0)
        self.assertEqual([w.text for w in words], ["раз", "два", "три"])
        self.assertAlmostEqual(words[0].start, 10.0)
        self.assertAlmostEqual(words[-1].end, 13.0)
        self.assertEqual(spread_words("  ", 0, 1), [])

    def test_between_includes_partially_covered_words(self):
        stream = Stream([TimedWord("длинное", 0.0, 5.0), TimedWord("б", 5.0, 5.2)])
        self.assertEqual([w.text for w in stream.between(4.0, 5.0)], ["длинное"])
        self.assertEqual([w.text for w in stream.between(4.0, 5.1)], ["длинное", "б"])
        self.assertEqual(stream.between(6.0, 9.0), [])

    def test_primary_appears_only_when_voting_changed_it(self):
        same = model_streams(run_data(chunk(0, 3, "был дома", verify="был дома")))
        self.assertEqual(set(same), {"v3_e2e_ctc"})
        changed = model_streams(
            run_data(chunk(0, 3, "был дома", primary="был домой", verify="был дома"))
        )
        self.assertIn("v3_e2e_rnnt", changed)

    def test_opinions_become_streams(self):
        data = run_data(chunk(0, 3, "был дома"))
        data.opinions["large-v3"] = [{"start": 0.0, "end": 3.0, "text": "был там"}]
        self.assertEqual([w.text for w in model_streams(data)["large-v3"].words], ["был", "там"])

    def test_chunk_without_word_times_is_spread(self):
        words = final_stream(run_data(chunk(4, 6, "без времени слов", words=False))).words
        self.assertAlmostEqual(words[0].start, 4.0)
        self.assertAlmostEqual(words[-1].end, 6.0)


class VariantTests(unittest.TestCase):
    def _variants(self, text, start, end, data, **kwargs):
        return find_variants(text, start, end, model_streams(data), **kwargs)

    def test_two_models_against_the_text(self):
        data = run_data(
            chunk(0, 4, "Вчера я был дома весь день", verify="вчера я был там весь день",
                  third="Вчера я был там весь день.")
        )  # fmt: skip
        variants = self._variants("Вчера я был дома весь день", 0, 4, data)
        self.assertEqual(len(variants), 1)
        self.assertEqual(variants[0].said, "дома")
        self.assertEqual(variants[0].backing, 2)
        self.assertEqual(variants[0].support, 0)
        tags = short_tags(MODELS.values())
        self.assertEqual(
            inline_variants("Вчера я был дома весь день", variants, tags),
            "Вчера я был {дома|C3 M2: там} весь день",
        )

    def test_neighbour_words_are_not_reported(self):
        # Реплика — середина фрагмента: слова соседей по краям не расхождение.
        text = "когда ты приехал домой вчера вечером расскажи"
        data = run_data(chunk(0, 7, text, verify=text, third=text))
        self.assertEqual(self._variants("домой вчера", 3.0, 5.0, data), [])

    def test_fillers_are_hidden_unless_asked(self):
        data = run_data(chunk(0, 4, "я ну пошёл гулять", verify="я пошёл гулять"))
        self.assertEqual(self._variants("я ну пошёл гулять", 0, 4, data), [])
        variants = self._variants("я ну пошёл гулять", 0, 4, data, minor=True)
        self.assertEqual([v.said for v in variants], ["ну"])

    def test_insertion_and_silence_are_readable(self):
        data = run_data(
            chunk(0, 5, "мы поехали утром туда", verify="мы потом поехали утром туда",
                  third="мы поехали туда")
        )  # fmt: skip
        text = "мы поехали утром туда"
        shown = inline_variants(text, self._variants(text, 0, 5, data), short_tags(MODELS.values()))
        self.assertIn("{+|C3: потом}", shown)
        self.assertIn("{утром|M2: —}", shown)

    def test_agreeing_models_give_nothing(self):
        data = run_data(chunk(0, 4, "Да, конечно.", verify="да конечно", third="Да — конечно!"))
        self.assertEqual(self._variants("Да, конечно.", 0, 4, data), [])

    def test_overlapping_places_are_joined(self):
        data = run_data(
            chunk(0, 5, "она пришла очень поздно домой", verify="она ушла очень рано домой",
                  third="она пришла совсем рано домой")
        )  # fmt: skip
        variants = self._variants("она пришла очень поздно домой", 0, 5, data)
        covered = [t for v in variants for t in range(v.first, v.last)]
        self.assertEqual(len(covered), len(set(covered)))


class LostTests(unittest.TestCase):
    def test_removed_phrase_is_found_once_for_all_models(self):
        said = "Мы были на даче. Потом приехал старший брат с собакой. Вот так."
        data = run_data(chunk(0, 12, said, verify=said.lower(), third=said))
        edited = Stream(spread_words("Мы были на даче. Вот так.", 0, 5))
        found = lost_phrases(edited, {"итог": final_stream(data), **model_streams(data)})
        self.assertEqual(len(found), 1)
        self.assertIn("старший брат", found[0].text)
        self.assertEqual(len(found[0].models), 3)

    def test_changed_endings_are_not_a_loss(self):
        data = run_data(chunk(0, 6, "старшая сестра приехала поздно вечером"))
        edited = Stream(spread_words("старший сестры приехали поздний вечера", 0, 6))
        self.assertEqual(lost_phrases(edited, {"итог": final_stream(data)}), [])

    def test_same_words_far_away_do_not_hide_a_loss(self):
        data = run_data(chunk(0, 5, "купили новый красный велосипед"))
        edited = Stream(spread_words("купили новый красный велосипед", 100, 105))
        self.assertEqual(len(lost_phrases(edited, {"итог": final_stream(data)})), 1)


class TagTests(unittest.TestCase):
    def test_tags_are_short_and_unique(self):
        tags = short_tags(["v3_e2e_ctc", "Qwen/a", "Qwen/b", "own.ckpt"])
        self.assertEqual(tags["v3_e2e_ctc"], "C3")
        self.assertEqual(tags["Qwen/a"], "Q")
        self.assertEqual(len(set(tags.values())), 4)


if __name__ == "__main__":
    unittest.main()
