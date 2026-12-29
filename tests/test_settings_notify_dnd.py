import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

from a2t_lib.dnd import audio_files
from a2t_lib.notify import should_notify, toast_xml
from a2t_lib.settings import load_settings, save_settings, settings_path


class TestSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "audio2text" / "settings.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_keeps_only_known_string_keys(self):
        save_settings(
            {"mode": "russian", "output_dir": "D:/out", "verify_model": "v3_e2e_ctc", "x": "y"},
            self.path,
        )
        self.assertEqual(
            load_settings(self.path),
            {"mode": "russian", "output_dir": "D:/out", "verify_model": "v3_e2e_ctc"},
        )
        self.assertFalse(self.path.with_suffix(".tmp").exists())

    def test_missing_or_corrupt_file_gives_empty_settings(self):
        self.assertEqual(load_settings(self.path), {})
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{broken", encoding="utf-8")
        self.assertEqual(load_settings(self.path), {})
        self.path.write_text(json.dumps(["list"]), encoding="utf-8")
        self.assertEqual(load_settings(self.path), {})

    def test_wrong_types_are_dropped(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps({"mode": 3, "dictionary_path": "C:/d.json"}), "utf-8")
        self.assertEqual(load_settings(self.path), {"dictionary_path": "C:/d.json"})

    def test_file_is_in_the_program_folder_and_old_one_is_still_read(self):
        home = Path(self.tmp.name) / "home"
        places = {"A2T_HOME": str(home), "APPDATA": self.tmp.name}
        with mock.patch.dict(os.environ, places):
            self.assertEqual(settings_path(), home / "settings.json")
            save_settings({"mode": "russian"}, self.path)
            self.assertEqual(load_settings(), {"mode": "russian"})
            save_settings({"mode": "fast"})
            self.assertEqual(load_settings(), {"mode": "fast"})


class TestNotify(unittest.TestCase):
    def test_only_long_runs_notify(self):
        self.assertFalse(should_notify(59.9))
        self.assertTrue(should_notify(60))
        self.assertTrue(should_notify(5, threshold=1))

    def test_toast_xml_escapes_text(self):
        xml = toast_xml("audio2text", "Готово — <запись> & «сессия».m4a")
        texts = [t.text for t in ElementTree.fromstring(xml).iter("text")]
        self.assertEqual(texts, ["audio2text", "Готово — <запись> & «сессия».m4a"])


class TestDropFiles(unittest.TestCase):
    def test_keeps_existing_audio_and_skips_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "Сессия 1.M4A"
            video = Path(tmp) / "b.mp4"
            text = Path(tmp) / "notes.txt"
            for path in (audio, video, text):
                path.write_bytes(b"x")
            dropped = [str(text), str(audio), tmp, str(Path(tmp) / "missing.mp3"), str(video)]
            self.assertEqual(audio_files(dropped), [audio, video])


if __name__ == "__main__":
    unittest.main()
