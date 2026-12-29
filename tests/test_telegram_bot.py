import tempfile
import unittest
from pathlib import Path

from a2t_lib.telegram_bot import (
    CLOUD_FILE_LIMIT,
    BotConfig,
    TelegramBot,
    extract_media,
    parse_allowed_ids,
    split_message,
)


class FakeApi:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.messages: list[tuple[int, str]] = []
        self.documents: list[tuple[int, Path]] = []
        self.edits: list[str] = []

    def call(self, method, http_timeout=None, **params):
        if method == "sendMessage":
            self.messages.append((params["chat_id"], params["text"]))
            return {"message_id": len(self.messages)}
        if method == "editMessageText":
            self.edits.append(params["text"])
            return {}
        if method == "getFile":
            return {"file_path": "voice/file_1.oga"}
        if method == "getMe":
            return {"username": "test_bot"}
        raise AssertionError(method)

    def download(self, file_path, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"audio")
        return target

    def send_document(self, chat_id, path, caption=""):
        self.documents.append((chat_id, path))


def message(user_id=1, **extra):
    return {"message_id": 7, "chat": {"id": 100}, "from": {"id": user_id}, **extra}


class TestHelpers(unittest.TestCase):
    def test_parse_allowed_ids_skips_garbage(self):
        self.assertEqual(parse_allowed_ids("123, 456;789 abc"), [123, 456, 789])

    def test_extract_media_voice_gets_extension(self):
        media = extract_media(message(voice={"file_id": "f", "mime_type": "audio/ogg"}))
        self.assertEqual(media[0], "f")
        self.assertTrue(media[1].startswith("voice_7."))

    def test_extract_media_rejects_non_audio_document(self):
        doc = {"file_id": "f", "file_name": "a.pdf", "mime_type": "application/pdf"}
        self.assertIsNone(extract_media(message(document=doc)))

    def test_extract_media_accepts_audio_by_extension(self):
        doc = {"file_id": "f", "file_name": "сессия.m4a", "mime_type": "application/octet-stream"}
        self.assertEqual(extract_media(message(document=doc))[1], "сессия.m4a")

    def test_forwarded_voice_is_accepted(self):
        voice = {"file_id": "f", "mime_type": "audio/ogg"}
        self.assertIsNotNone(extract_media(message(forward_origin={"type": "user"}, voice=voice)))

    def test_extract_media_sanitizes_name(self):
        doc = {"file_id": "f", "file_name": "a:b?.m4a", "mime_type": "audio/mp4"}
        self.assertEqual(extract_media(message(document=doc))[1], "a_b_.m4a")

    def test_split_message_respects_limit(self):
        text = "\n".join(f"строка {i}" for i in range(500))
        parts = split_message(text, limit=300)
        self.assertTrue(all(len(p) <= 300 for p in parts))
        self.assertEqual("".join(parts).strip(), text)

    def test_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "telegram.json"
            BotConfig(token="t", allowed_ids=[5], enabled=True).save(path)
            cfg = BotConfig.load(path)
            self.assertEqual((cfg.token, cfg.allowed_ids, cfg.enabled), ("t", [5], True))
            self.assertFalse(cfg.is_local_server)


class TestBot(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.api = FakeApi(self.tmp)
        self.calls = []

        def transcribe(audio, mode, out, progress):
            self.calls.append((audio.name, mode))
            progress(0.5)
            result = out / "x_final.txt"
            result.write_text("[00:00] привет", encoding="utf-8")
            (out / "x_final_plain.txt").write_text("привет", encoding="utf-8")
            return result

        cfg = BotConfig(token="t", allowed_ids=[1], download_dir=str(self.tmp))
        self.bot = TelegramBot(cfg, transcribe, api=self.api)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_unknown_user_gets_own_id(self):
        self.bot.handle_message(message(user_id=42, text="/start"))
        self.assertIn("42", self.api.messages[0][1])
        self.assertEqual(self.bot._jobs.qsize(), 0)

    def test_mode_command_changes_mode(self):
        self.bot.handle_message(message(text="/fast"))
        self.bot.handle_message(message(voice={"file_id": "f", "file_size": 10}))
        self.assertEqual(self.bot._jobs.get_nowait().mode, "fast")

    def test_too_big_file_on_cloud_api_is_rejected(self):
        self.bot.handle_message(message(voice={"file_id": "f", "file_size": CLOUD_FILE_LIMIT + 1}))
        self.assertEqual(self.bot._jobs.qsize(), 0)
        self.assertIn("20 МБ", self.api.messages[-1][1])

    def test_big_file_allowed_with_local_server(self):
        self.bot.config.api_base = "http://127.0.0.1:8081"
        self.bot.handle_message(message(voice={"file_id": "f", "file_size": CLOUD_FILE_LIMIT + 1}))
        self.assertEqual(self.bot._jobs.qsize(), 1)

    def test_job_runs_and_delivers_text_and_file(self):
        self.bot.handle_message(message(voice={"file_id": "f", "file_size": 10}))
        self.bot._run_job(self.bot._jobs.get_nowait())
        self.assertEqual(self.calls[0][1], "russian")
        self.assertIn("привет", [text for _, text in self.api.messages])
        self.assertEqual(self.api.documents[0][1].name, "x_final.txt")
        self.assertTrue(any(e.startswith("Готово") for e in self.api.edits))


if __name__ == "__main__":
    unittest.main()
