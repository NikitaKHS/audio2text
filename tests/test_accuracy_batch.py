"""Пакетная GigaAM-инференция: порядок строк контрольной точки, продолжение, нехватка VRAM."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

from a2t_lib import accuracy
from a2t_lib.accuracy import AccuracyRow, SpeechChunk
from a2t_lib.hypotheses import load_data

SR = 16_000


class FakeWord:
    def __init__(self, start: float, end: float) -> None:
        self.text = "слово"
        self.start = start
        self.end = end


class FakeModel:
    """Повторяет интерфейс GigaAMASR: forward + _decode. Текст = номер фрагмента в сэмплах."""

    def __init__(self, oom_above: int | None = None) -> None:
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self.batch_sizes: list[int] = []
        self.oom_above = oom_above

    def forward(self, wav, length):
        if self.oom_above is not None and wav.shape[0] > self.oom_above:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.batch_sizes.append(wav.shape[0])
        for i in range(wav.shape[0]):
            # Хвост короче максимальной длины обязан быть дополнен нулями.
            assert torch.all(wav[i, int(length[i]) :] == 0)
        return wav, length

    def _decode(self, encoded, encoded_len, wav_lens, word_timestamps):
        out = []
        for i in range(encoded.shape[0]):
            index = int(encoded[i].max().item())
            seconds = int(encoded_len[i]) / SR
            words = [FakeWord(0.5, seconds - 0.5)] if word_timestamps else None
            out.append((f"фрагмент номер {index} про сон", words))
        return out


class SilentModel(FakeModel):
    """Молчит на фрагменте silent_index: всегда или только внутри пакета."""

    def __init__(self, silent_index: int, *, only_in_batch: bool) -> None:
        super().__init__()
        self.silent_index = silent_index
        self.only_in_batch = only_in_batch

    def _decode(self, encoded, encoded_len, wav_lens, word_timestamps):
        out = super()._decode(encoded, encoded_len, wav_lens, word_timestamps)
        for i in range(encoded.shape[0]):
            # Расширенное окно начинается с тишины: номер берём по максимуму.
            index = int(encoded[i].max().item())
            batched = encoded.shape[0] > 1
            if index == self.silent_index and (batched or not self.only_in_batch):
                out[i] = ("", [] if word_timestamps else None)
        return out


class WordingModel(FakeModel):
    """Слышит тот же фрагмент, но конец фразы иначе."""

    def __init__(self, tail: str) -> None:
        super().__init__()
        self.tail = tail

    def _decode(self, encoded, encoded_len, wav_lens, word_timestamps):
        out = super()._decode(encoded, encoded_len, wav_lens, word_timestamps)
        return [(text.replace("про сон", self.tail), words) for text, words in out]


class DualHeadModel(FakeModel):
    """Как GigaAM-v4: два выхода, raw и e2e; считать нужно только e2e."""

    def __init__(self, *, with_heads: bool = True) -> None:
        super().__init__()
        self.decoded: list[str] = []
        if with_heads:
            self.heads = {"raw": "raw", "e2e": "e2e"}
            self.decodings = {"raw": "raw", "e2e": "e2e"}

    def _decode_head(self, head, _decoding, encoded, encoded_len, wav_lens, word_timestamps):
        self.decoded.append(head)
        return super()._decode(encoded, encoded_len, wav_lens, word_timestamps)

    def _decode(self, encoded, encoded_len, wav_lens, word_timestamps):
        return {
            "raw": [("сырой текст", None)] * encoded.shape[0],
            "e2e": super()._decode(encoded, encoded_len, wav_lens, word_timestamps),
        }


class FakeThird:
    """Подмена QwenTranscriber: текст по шаблону с номером фрагмента."""

    def __init__(self, template: str) -> None:
        self.template = template
        self.batch_sizes: list[int] = []
        self.closed = False

    def transcribe(self, batch):
        self.batch_sizes.append(len(batch))
        return [self.template.format(int(np.max(samples))) for samples in batch]

    def close(self):
        self.closed = True


def _chunks(count: int) -> list[SpeechChunk]:
    # Разная длина фрагментов, чтобы в пакете было дополнение нулями.
    chunks, pos = [], 0
    for i in range(count):
        length = SR * (2 + i % 3)
        chunks.append(SpeechChunk(i, pos, pos + length))
        pos += length + SR
    return chunks


def _audio(chunks: list[SpeechChunk]):
    audio = np.zeros(chunks[-1].end_sample + SR, dtype=np.float32)
    for chunk in chunks:
        audio[chunk.start_sample : chunk.end_sample] = chunk.index
    return audio


@unittest.skipIf(torch is None, "нужен torch")
class TestTranscribeBatch(unittest.TestCase):
    def test_batch_pads_and_returns_word_bounds(self):
        model = FakeModel()
        out = accuracy._transcribe_batch(
            model, [np.full(SR * 2, 3.0), np.full(SR * 4, 5.0)], word_timestamps=True
        )
        self.assertEqual(model.batch_sizes, [2])
        self.assertEqual(
            [o.text for o in out], ["фрагмент номер 3 про сон", "фрагмент номер 5 про сон"]
        )
        self.assertEqual((out[0].speech_start, out[0].speech_end), (0.5, 1.5))
        self.assertEqual((out[1].speech_start, out[1].speech_end), (0.5, 3.5))

    def test_dual_head_model_uses_punctuated_output_only(self):
        model = DualHeadModel()
        out = accuracy._transcribe_batch(model, [np.full(SR * 2, 4.0)], word_timestamps=True)
        self.assertEqual(out[0].text, "фрагмент номер 4 про сон")
        self.assertEqual(model.decoded, ["e2e"])
        self.assertEqual(out[0].speech_end, 1.5)

    def test_dict_result_without_heads_is_understood(self):
        out = accuracy._transcribe_batch(DualHeadModel(with_heads=False), [np.full(SR, 6.0)])
        self.assertEqual(out[0].text, "фрагмент номер 6 про сон")

    def test_tiny_sample_is_padded_to_the_minimum(self):
        model = FakeModel()
        accuracy._transcribe_batch(model, [np.full(10, 2.0)])
        self.assertEqual(model.batch_sizes, [1])


class TestRowBounds(unittest.TestCase):
    def test_bounds_use_words_with_padding_inside_chunk(self):
        row = AccuracyRow(SpeechChunk(0, 0, SR * 10), "a", "a", 2.0, 7.0)
        self.assertEqual(row.bounds, (2.0 - accuracy.WORD_BOUND_PAD, 7.0 + accuracy.WORD_BOUND_PAD))

    def test_bounds_clamped_to_chunk_and_fallback_without_words(self):
        chunk = SpeechChunk(0, SR, SR * 3)
        self.assertEqual(AccuracyRow(chunk, "a", "a", 1.05, 2.99).bounds, (1.0, 3.0))
        self.assertEqual(AccuracyRow(chunk, "a", "a").bounds, (1.0, 3.0))
        self.assertEqual(AccuracyRow(chunk, "a", "a", 2.9, 1.2).bounds, (1.0, 3.0))


@unittest.skipIf(torch is None, "нужен torch")
class TestHighAccuracyLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.audio_path = self.dir / "session.m4a"
        self.audio_path.write_bytes(b"fake")
        self.chunks = _chunks(7)
        self.models = {"primary": FakeModel(), "verify": FakeModel()}

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, **kwargs):
        gigaam = types.SimpleNamespace(load_model=lambda name, **_kw: self.models[name])
        with (
            mock.patch.dict(sys.modules, {"gigaam": gigaam}),
            mock.patch("faster_whisper.audio.decode_audio", return_value=_audio(self.chunks)),
            mock.patch.object(accuracy, "build_speech_chunks", return_value=self.chunks),
        ):
            return accuracy.transcribe_high_accuracy(
                self.audio_path,
                primary_model_name="primary",
                verify_model_name="verify",
                **kwargs,
            )

    def _text_order(self, path: Path) -> list[int]:
        return [
            int(line.split("номер ")[1].split()[0])
            for line in path.read_text("utf-8").splitlines()
            if "номер" in line
        ]

    def test_batches_keep_order_and_tighten_bounds(self):
        paths = self._run(batch_size=3)
        self.assertEqual(self.models["primary"].batch_sizes, [3, 3, 1])
        self.assertEqual(self.models["verify"].batch_sizes, [3, 3, 1])
        self.assertEqual(self._text_order(paths["plain"]), list(range(7)))
        self.assertFalse(paths["checkpoint"].exists())
        # Первый сегмент начинается по первому слову, а не по началу VAD-фрагмента.
        self.assertIn("00:00:00,350 --> ", paths["srt"].read_text("utf-8"))

    def test_cancel_then_resume_continues_from_checkpoint(self):
        calls = {"n": 0}

        def progress(done, total, seconds):
            calls["n"] += 1

        with self.assertRaises(InterruptedError):
            self._run(batch_size=3, progress=progress, cancel_check=lambda: calls["n"] >= 1)
        checkpoint = accuracy.high_accuracy_paths(self.audio_path)["checkpoint"]
        rows = [json.loads(line) for line in checkpoint.read_text("utf-8").splitlines()[1:]]
        self.assertEqual([row["index"] for row in rows], [0, 1, 2])
        self.assertIn("speech_start", rows[0])

        self.models = {"primary": FakeModel(), "verify": FakeModel()}
        paths = self._run(batch_size=3)
        self.assertEqual(self.models["primary"].batch_sizes, [3, 1])
        self.assertEqual(self._text_order(paths["plain"]), list(range(7)))

    def test_empty_primary_is_retried_alone_with_padding(self):
        self.models = {"primary": SilentModel(2, only_in_batch=True), "verify": FakeModel()}
        paths = self._run(batch_size=3)
        self.assertEqual(self._text_order(paths["plain"]), list(range(7)))
        # Повтор шёл отдельным проходом из одного расширенного фрагмента.
        self.assertIn(1, self.models["primary"].batch_sizes)
        self.assertNotIn("только от", paths["review"].read_text("utf-8"))

    def test_verify_text_used_when_primary_stays_empty(self):
        self.models = {"primary": SilentModel(3, only_in_batch=False), "verify": FakeModel()}
        paths = self._run(batch_size=3)
        self.assertEqual(self._text_order(paths["plain"]), list(range(7)))
        self.assertIn("текст только от verify", paths["review"].read_text("utf-8"))

    def test_out_of_memory_halves_batch(self):
        self.models = {"primary": FakeModel(oom_above=2), "verify": FakeModel()}
        messages: list[str] = []
        paths = self._run(batch_size=8, log=messages.append)
        self.assertEqual(self.models["primary"].batch_sizes, [2, 2, 2, 1])
        self.assertTrue(any("уменьшаю пакет до 2" in m for m in messages))
        self.assertEqual(self._text_order(paths["plain"]), list(range(7)))

    def test_third_model_votes_with_verify_against_primary(self):
        self.models["verify"] = WordingModel("про сны")
        third = FakeThird("фрагмент номер {} про сны")
        with mock.patch("a2t_lib.qwen_asr.QwenTranscriber", return_value=third):
            paths = self._run(batch_size=3, voter_names=["qwen"])
        self.assertEqual(third.batch_sizes, [3, 3, 1])
        self.assertTrue(third.closed)
        plain = paths["plain"].read_text("utf-8")
        self.assertIn("номер 4 про сны", plain)
        self.assertNotIn("про сон", plain)
        self.assertIn("«сон» → «сны»", paths["log"].read_text("utf-8"))
        self.assertNotIn("согласие=", paths["review"].read_text("utf-8"))

    def test_gigaam_can_be_the_third_voice(self):
        self.models["verify"] = WordingModel("про сны")
        self.models["multilingual_v2_rnnt"] = WordingModel("про сны")
        with mock.patch.object(accuracy, "ensure_model") as ensure:
            paths = self._run(batch_size=4, voter_names=["multilingual_v2_rnnt"])
        self.assertIn("multilingual_v2_rnnt", [call.args[0] for call in ensure.call_args_list])
        self.assertEqual(self.models["multilingual_v2_rnnt"].batch_sizes, [4, 3])
        self.assertIn("номер 4 про сны", paths["plain"].read_text("utf-8"))

    def test_four_models_need_a_majority(self):
        # CTC согласна с основой, двое слышат иначе: два голоса против двух — текст прежний.
        self.models["v4_rnnt"] = WordingModel("про сны")
        self.models["multilingual_v2_rnnt"] = WordingModel("про сны")
        voters = ["v4_rnnt", "multilingual_v2_rnnt"]
        with mock.patch.object(accuracy, "ensure_model"):
            paths = self._run(batch_size=4, voter_names=voters)
        self.assertIn("номер 4 про сон", paths["plain"].read_text("utf-8"))
        data = load_data(paths["data"])
        self.assertEqual((data.models["third"], data.models["fourth"]), tuple(voters))
        self.assertEqual(data.chunks[4]["fourth"], "фрагмент номер 4 про сны")

        self.models["verify"] = WordingModel("про сны")
        with mock.patch.object(accuracy, "ensure_model"):
            paths = self._run(batch_size=4, voter_names=voters)
        self.assertIn("номер 4 про сны", paths["plain"].read_text("utf-8"))

    def test_more_than_two_extra_voters_are_refused(self):
        with self.assertRaisesRegex(ValueError, "не больше 2"):
            self._run(voter_names=["a", "b", "c"])

    def test_data_file_keeps_every_hypothesis(self):
        self.models["verify"] = WordingModel("про сны")
        third = FakeThird("фрагмент номер {} про сны")
        with mock.patch("a2t_lib.qwen_asr.QwenTranscriber", return_value=third):
            paths = self._run(batch_size=3, voter_names=["qwen"])
        data = load_data(paths["data"])
        self.assertEqual(data.models, {"primary": "primary", "verify": "verify", "third": "qwen"})
        self.assertEqual(len(data.chunks), 7)
        self.assertEqual(data.chunks[4]["primary"], "фрагмент номер 4 про сон")
        self.assertEqual(data.chunks[4]["verify"], "фрагмент номер 4 про сны")
        self.assertEqual(data.chunks[4]["final"], "фрагмент номер 4 про сны")
        self.assertTrue(data.chunks[4]["words"])
        self.assertFalse(paths["checkpoint"].exists())

    def test_arbiter_picks_variant_in_disputed_chunks_and_marks_review(self):
        self.models["verify"] = WordingModel("о чём-то совсем другом сегодня")
        third = FakeThird("абсолютно иные слова {}")
        arbiter = mock.Mock()
        arbiter.choose.return_value = 1
        with (
            mock.patch("a2t_lib.qwen_asr.QwenTranscriber", return_value=third),
            mock.patch("a2t_lib.arbiter.Arbiter", return_value=arbiter),
        ):
            paths = self._run(batch_size=4, voter_names=["qwen"], arbiter_model_name="llm")
        self.assertEqual(arbiter.choose.call_count, 7)
        candidates, before, after = arbiter.choose.call_args_list[3].args
        self.assertEqual(len(candidates), 3)
        self.assertEqual(len(before), 2)
        arbiter.close.assert_called_once()
        self.assertIn("совсем другом", paths["plain"].read_text("utf-8"))
        review = paths["review"].read_text("utf-8")
        self.assertIn("LLM выбрала вариант verify", review)
        self.assertIn("ИТОГ:", review)

    def test_dictionary_is_applied_and_logged(self):
        dictionary = self.dir / "dict.json"
        dictionary.write_text(json.dumps({"сон": "сновидение"}, ensure_ascii=False), "utf-8")
        paths = self._run(batch_size=4, dictionary_path=dictionary)
        self.assertIn("про сновидение", paths["plain"].read_text("utf-8"))
        log = paths["log"].read_text("utf-8")
        self.assertIn("# Глобальный словарь", log)
        self.assertIn("Итого по словарю: 7 замен", log)


if __name__ == "__main__":
    unittest.main()
