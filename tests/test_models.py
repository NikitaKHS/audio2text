"""Список моделей: проверка скачанного, версии пакетов, загрузка с докачкой. Без сети."""

import hashlib
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from a2t_lib import models


class RegistryTests(unittest.TestCase):
    def test_ids_are_unique_and_roles_are_known(self):
        ids = [m.id for m in models.MODELS]
        self.assertEqual(len(ids), len(set(ids)))
        for model in models.MODELS:
            self.assertTrue(set(model.roles) <= set(models.ROLE_TITLES), model.id)

    def test_profiles_use_models_with_matching_roles(self):
        for profile in models.PROFILES:
            self.assertIn(models.PRIMARY, models.find_model(profile.primary).roles)
            self.assertIn(models.VERIFY, models.find_model(profile.verify).roles)
            for name in profile.voters:
                self.assertIn(models.VOTER, models.find_model(name).roles)
            self.assertEqual(len(set(profile.models)), len(profile.models))
        self.assertIsNotNone(models.find_profile(models.DEFAULT_PROFILE))

    def test_match_profile(self):
        best = models.find_profile("max")
        self.assertEqual(
            models.match_profile(best.primary, best.verify, reversed(best.voters)), best
        )
        self.assertEqual(models.match_profile("v3_e2e_rnnt", "v3_e2e_ctc").id, "duo")
        self.assertIsNone(models.match_profile("own.ckpt", "v3_e2e_ctc"))

    def test_model_title_falls_back_to_file_name(self):
        self.assertEqual(models.model_title("v4_ctc"), "GigaAM-v4 CTC")
        self.assertEqual(models.model_title("C:/models/best.ckpt"), "best.ckpt")


class DownloadedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        patcher = mock.patch.object(models, "gigaam_cache_dir", return_value=self.root / "giga")
        patcher.start()
        self.addCleanup(patcher.stop)
        env = mock.patch.dict("os.environ", {"HF_HUB_CACHE": str(self.root / "hub")})
        env.start()
        self.addCleanup(env.stop)

    def _snapshot(self, repo: str, *files: str) -> Path:
        folder = self.root / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / "abc"
        folder.mkdir(parents=True)
        for name in files:
            (folder / name).write_text("{}", encoding="utf-8")
        return folder

    def test_gigaam_needs_weights_and_tokenizers(self):
        folder = self.root / "giga"
        folder.mkdir()
        (folder / "v4_rnnt.ckpt").write_bytes(b"x")
        self.assertFalse(models.is_downloaded("v4_rnnt"))
        for head in ("raw", "e2e"):
            (folder / f"v4_rnnt_{head}_tokenizer.model").write_bytes(b"x")
        self.assertTrue(models.is_downloaded("v4_rnnt"))

    def test_hf_snapshot_must_be_complete(self):
        repo = "Qwen/Qwen3-ASR-0.6B-hf"
        folder = self._snapshot(repo, "config.json")
        self.assertIsNone(models.hf_snapshot(repo))
        index = {"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"}}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
        (folder / "m-1.safetensors").write_bytes(b"x")
        self.assertIsNone(models.hf_snapshot(repo))
        (folder / "m-2.safetensors").write_bytes(b"x")
        self.assertEqual(models.hf_snapshot(repo), folder)

    def test_whisper_uses_model_bin(self):
        self._snapshot("Systran/faster-whisper-large-v3", "config.json", "model.bin")
        self.assertTrue(models.is_downloaded("large-v3"))

    def test_own_checkpoint_is_a_file(self):
        path = self.root / "best.ckpt"
        self.assertFalse(models.is_downloaded(str(path)))
        path.write_bytes(b"x")
        self.assertTrue(models.is_downloaded(str(path)))

    def test_missing_models_skips_own_checkpoints(self):
        names = [m.id for m in models.missing_models(["v3_e2e_ctc", "own.ckpt"])]
        self.assertEqual(names, ["v3_e2e_ctc"])


class PackageTests(unittest.TestCase):
    def test_old_package_is_reported_with_the_script_to_run(self):
        model = models.find_model("v4_rnnt")
        with (
            mock.patch.object(models, "find_spec", return_value=object()),
            mock.patch.object(models, "version", return_value="0.2.0"),
        ):
            problem = models.package_problem(model)
        self.assertIn("setup_accuracy.bat", problem)
        self.assertIn("0.2.0", problem)

    def test_new_package_is_fine(self):
        with (
            mock.patch.object(models, "find_spec", return_value=object()),
            mock.patch.object(models, "version", return_value="1.0.0"),
        ):
            self.assertEqual(models.package_problem(models.find_model("v4_rnnt")), "")

    def test_version_tuple_ignores_suffixes(self):
        self.assertEqual(models._version_tuple("5.22.1"), (5, 22, 1))
        self.assertGreaterEqual(models._version_tuple("5.23.0.dev0"), (5, 22))


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200) -> None:
        super().__init__(data)
        self.status = status


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.target = Path(self.tmp.name) / "m" / "v4_ctc.ckpt"
        self.part = self.target.with_name("v4_ctc.ckpt.part")
        self.data = b"0123456789" * 100
        self.md5 = hashlib.md5(self.data).hexdigest()

    def _fetch(self, response, **kwargs):
        with mock.patch.object(models.urllib.request, "urlopen", side_effect=[response]) as call:
            models._fetch("https://example.test/x", self.target, md5=self.md5, **kwargs)
        return call.call_args.args[0]

    def test_downloads_and_renames(self):
        seen = []
        self._fetch(FakeResponse(self.data), progress=seen.append)
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertFalse(self.part.exists())
        self.assertEqual(seen[-1], len(self.data))

    def test_resumes_from_part_file(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.data[:300])
        request = self._fetch(FakeResponse(self.data[300:], status=206))
        self.assertEqual(request.get_header("Range"), "bytes=300-")
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_restarts_when_server_ignores_range(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(b"garbage")
        self._fetch(FakeResponse(self.data, status=200))
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_finished_part_is_accepted(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.data)
        error = urllib.error.HTTPError("u", 416, "range", {}, None)
        self._fetch(error)
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_wrong_checksum_removes_the_file(self):
        with self.assertRaisesRegex(RuntimeError, "ещё раз"):
            self._fetch(FakeResponse(b"broken"))
        self.assertFalse(self.target.exists())
        self.assertFalse(self.part.exists())

    def test_cancel_keeps_part_for_later(self):
        with self.assertRaises(InterruptedError):
            self._fetch(FakeResponse(self.data), cancel_check=lambda: True)
        self.assertTrue(self.part.exists())
        self.assertFalse(self.target.exists())


class EnsureTests(unittest.TestCase):
    def test_unknown_names_are_left_to_the_loader(self):
        models.ensure_model("models/finetuned/best.ckpt")

    def test_package_problem_stops_before_download(self):
        with (
            mock.patch.object(models, "package_problem", return_value="Обновите."),
            mock.patch.object(models, "download_model") as download,
            self.assertRaisesRegex(RuntimeError, "Обновите"),
        ):
            models.ensure_model("v4_rnnt")
        download.assert_not_called()

    def test_download_progress_goes_to_log(self):
        def fake(_model_id, *, progress, cancel_check):
            for done in (0, 100, 236, 472):
                progress(done, 472)

        lines: list[str] = []
        with (
            mock.patch.object(models, "package_problem", return_value=""),
            mock.patch.object(models, "model_path", return_value=None),
            mock.patch.object(models, "download_model", side_effect=fake),
        ):
            models.ensure_model("v4_ctc", log=lines.append)
        self.assertIn("472 МБ", lines[0])
        self.assertEqual([line.split()[-1] for line in lines[1:]], ["20%", "50%", "100%"])

    def test_gated_model_is_not_downloaded_automatically(self):
        with (
            mock.patch.object(models, "model_path", return_value=None),
            self.assertRaisesRegex(RuntimeError, "setup_diarization.bat"),
        ):
            models.download_model("pyannote")


if __name__ == "__main__":
    unittest.main()
