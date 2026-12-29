"""Тесты резюме сессии: разбивка, промпты и HTTP к Ollama (сеть замокана)."""

import io
import json
import tempfile
import unittest
import urllib.error
from datetime import datetime
from pathlib import Path

from a2t_lib import summary
from a2t_lib.summary import (
    DEFAULT_TEMPLATE,
    DRAFT_HEADER,
    ModelMissing,
    OllamaClient,
    OllamaUnavailable,
    build_final_prompt,
    build_partial_prompt,
    check_local_url,
    chunk_budget_chars,
    chunk_lines,
    compact_transcript,
    group_notes,
    has_model,
    load_template,
    render_summary,
    save_summary,
    strip_thinking,
    summarize_transcript,
    summary_paths,
)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeOllama:
    """Подменяет urllib: отвечает на /api/tags и /api/chat, запоминает запросы."""

    def __init__(self, models=("qwen3:14b",), reply="ответ", fail=None, reject_think=False):
        self.models = list(models)
        self.reply = reply
        self.fail = fail
        self.reject_think = reject_think
        self.requests: list[tuple[str, dict | None]] = []

    def __call__(self, request, timeout):
        payload = json.loads(request.data.decode("utf-8")) if request.data else None
        self.requests.append((request.full_url, payload))
        if self.fail is not None:
            raise self.fail
        if request.full_url.endswith("/api/tags"):
            body = {"models": [{"name": m} for m in self.models]}
        else:
            if self.reject_think and "think" in payload:
                raise urllib.error.HTTPError(
                    request.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(b'{"error":"model does not support thinking"}'),
                )
            content = self.reply(payload) if callable(self.reply) else self.reply
            body = {"message": {"role": "assistant", "content": content}}
        return FakeResponse(json.dumps(body).encode("utf-8"))

    @property
    def chats(self):
        return [p for url, p in self.requests if url.endswith("/api/chat")]


WHISPER_TXT = """# Расшифровка: session.m4a

[00:00:01.000 -> 00:00:04.500] Здравствуйте, с чем вы пришли сегодня?

[00:01:02.250 -> 00:01:09.000] Я хочу разобраться с тревогой на работе.
"""

SPEAKER_TXT = "[0:00:01] Психолог: Здравствуйте.\n\n[1:02:03] Клиент: Мне тревожно."


class TestCompact(unittest.TestCase):
    def test_whisper_ranges_become_short_clock(self):
        self.assertEqual(
            compact_transcript(WHISPER_TXT),
            [
                "[00:00:01] Здравствуйте, с чем вы пришли сегодня?",
                "[00:01:02] Я хочу разобраться с тревогой на работе.",
            ],
        )

    def test_speaker_lines_are_padded(self):
        self.assertEqual(
            compact_transcript(SPEAKER_TXT),
            ["[00:00:01] Психолог: Здравствуйте.", "[01:02:03] Клиент: Мне тревожно."],
        )


class TestChunking(unittest.TestCase):
    def test_lines_are_grouped_under_limit(self):
        lines = [f"[00:00:{i:02d}] " + "слово " * 10 for i in range(50)]
        chunks = chunk_lines(lines, 300)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 300 for c in chunks))
        self.assertEqual("\n".join(chunks).split("\n"), lines)

    def test_overlong_line_is_split_by_words(self):
        chunks = chunk_lines(["а " * 500], 100)
        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertEqual(" ".join(chunks).split(), ["а"] * 500)

    def test_ninety_minute_session_needs_several_chunks_at_16k(self):
        # ~90 минут речи ≈ 13 тыс. слов ≈ 95 тыс. символов.
        line = "[00:00:00] Клиент: " + "мне кажется что я снова не справляюсь " * 4
        lines = [line] * 600
        budget = chunk_budget_chars(16384, DEFAULT_TEMPLATE)
        chunks = chunk_lines(lines, budget)
        self.assertGreaterEqual(len(chunks), 3)
        # Часть плюс шаблон и ответ должны умещаться в контекст.
        self.assertLess(budget / summary.CHARS_PER_TOKEN, 16384 - summary.OUTPUT_RESERVE_TOKENS)

    def test_budget_has_floor(self):
        self.assertEqual(chunk_budget_chars(1024, DEFAULT_TEMPLATE), summary.MIN_CHUNK_CHARS)

    def test_group_notes_never_leaves_singletons(self):
        groups = group_notes(["x" * 100] * 5, 250)
        self.assertTrue(all(len(g) >= 2 for g in groups))
        self.assertEqual(sum(len(g) for g in groups), 5)


class TestPrompts(unittest.TestCase):
    def test_partial_prompt_contains_template_and_position(self):
        prompt = build_partial_prompt("[00:00:01] текст", 2, 3, "## Темы")
        self.assertIn("часть 2 из 3", prompt)
        self.assertIn("## Темы", prompt)
        self.assertIn("[00:00:01] текст", prompt)

    def test_final_prompt_keeps_order(self):
        prompt = build_final_prompt(["первая", "вторая"], "## Темы")
        self.assertLess(prompt.index("первая"), prompt.index("вторая"))

    def test_strip_thinking(self):
        self.assertEqual(strip_thinking("<think>хм</think>\n## Темы"), "## Темы")

    def test_has_model_latest(self):
        self.assertTrue(has_model("qwen3", ["qwen3:latest"]))
        self.assertTrue(has_model("qwen3:14b", ["qwen3:14b"]))
        self.assertFalse(has_model("qwen3:14b", ["qwen3:8b"]))

    def test_render_starts_with_draft_header(self):
        text = render_summary("## Темы", source_name="a.m4a", model="m", when=datetime(2026, 1, 2))
        self.assertTrue(text.startswith(f"**{DRAFT_HEADER}**"))
        self.assertIn("02.01.2026", text)


class TestLocalOnly(unittest.TestCase):
    def test_accepts_localhost(self):
        self.assertEqual(check_local_url("http://localhost:11434/"), "http://localhost:11434")
        check_local_url("http://127.0.0.1:11434")

    def test_rejects_remote_hosts(self):
        for url in (
            "https://api.example.com",
            "http://192.168.1.5:11434",
            "http://localhost.evil.com:11434",
            "file:///etc/passwd",
        ):
            with self.assertRaises(ValueError, msg=url):
                OllamaClient(url)


class TestOllamaClient(unittest.TestCase):
    def test_unavailable_when_connection_refused(self):
        fake = FakeOllama(fail=urllib.error.URLError(ConnectionRefusedError()))
        with self.assertRaises(OllamaUnavailable):
            OllamaClient(open_fn=fake).list_models()

    def test_chat_payload(self):
        fake = FakeOllama(reply="<think>…</think>Итог")
        answer = OllamaClient(open_fn=fake).chat("qwen3:14b", "sys", "user", 16384)
        self.assertEqual(answer, "Итог")
        payload = fake.chats[0]
        self.assertEqual(payload["options"]["num_ctx"], 16384)
        self.assertFalse(payload["stream"])
        self.assertEqual(fake.requests[0][0], "http://127.0.0.1:11434/api/chat")

    def test_retries_without_think_for_models_that_reject_it(self):
        fake = FakeOllama(reject_think=True, reply="ok")
        self.assertEqual(OllamaClient(open_fn=fake).chat("gemma4:12b", "s", "u", 8192), "ok")
        self.assertNotIn("think", fake.chats[-1])


class TestSummarize(unittest.TestCase):
    def test_missing_model(self):
        client = OllamaClient(open_fn=FakeOllama(models=["llama3:8b"]))
        with self.assertRaises(ModelMissing) as ctx:
            summarize_transcript(WHISPER_TXT, client=client, model="qwen3:14b")
        self.assertIn("ollama pull qwen3:14b", str(ctx.exception))

    def test_short_transcript_single_call(self):
        fake = FakeOllama(reply="## Темы\n- тревога")
        body = summarize_transcript(WHISPER_TXT, client=OllamaClient(open_fn=fake))
        self.assertEqual(body, "## Темы\n- тревога")
        self.assertEqual(len(fake.chats), 1)
        self.assertIn("[00:01:02] Я хочу", fake.chats[0]["messages"][1]["content"])

    def test_long_transcript_map_then_final(self):
        def reply(payload):
            text = payload["messages"][1]["content"]
            return "ИТОГ" if "итоговое резюме" in text else "заметки"

        fake = FakeOllama(reply=reply)
        lines = "\n".join(f"[00:{i // 60:02d}:{i % 60:02d}] " + "слово " * 40 for i in range(200))
        steps = []
        body = summarize_transcript(
            lines,
            client=OllamaClient(open_fn=fake),
            num_ctx=8192,
            progress=lambda done, total, label: steps.append((done, total)),
        )
        self.assertEqual(body, "ИТОГ")
        self.assertGreater(len(fake.chats), 2)
        self.assertEqual(steps[-1][0], steps[-1][1])
        final = fake.chats[-1]["messages"][1]["content"]
        self.assertIn("заметки", final)

    def test_cancel_stops_before_request(self):
        fake = FakeOllama()
        with self.assertRaises(InterruptedError):
            summarize_transcript(
                WHISPER_TXT, client=OllamaClient(open_fn=fake), cancel_check=lambda: True
            )
        self.assertEqual(fake.chats, [])


class TestFiles(unittest.TestCase):
    def test_summary_paths_strip_engine_suffix(self):
        self.assertEqual(summary_paths(Path("d/s1_final.txt"))["md"], Path("d/s1_summary.md"))
        self.assertEqual(
            summary_paths(Path("d/s1_high_accuracy.txt"))["docx"], Path("d/s1_summary.docx")
        )
        self.assertEqual(summary_paths(Path("d/notes.txt"))["md"], Path("d/notes_summary.md"))

    def test_template_falls_back_to_default(self):
        self.assertEqual(load_template(Path("нет_такого_файла.md")), DEFAULT_TEMPLATE)

    def test_template_read_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.md"
            path.write_text("## Моё\n", encoding="utf-8")
            self.assertEqual(load_template(path), "## Моё")

    def test_save_summary_writes_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            transcript = Path(tmp) / "s_final.txt"
            text = render_summary("## Темы\n- a", source_name="s", model="m", when=datetime.now())
            saved = save_summary(transcript, text)
            self.assertEqual(saved[0].name, "s_summary.md")
            self.assertEqual(saved[0].read_text(encoding="utf-8"), text)
            for path in saved[1:]:
                self.assertEqual(path.suffix, ".docx")
                self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
