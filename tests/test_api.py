"""Команды: одни и те же в терминале и по MCP, с понятными ответами и ошибками."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import a2t
from a2t_lib import api, mcp_server
from a2t_lib.api import ApiError
from a2t_lib.hardware import GpuLoad
from a2t_lib.hypotheses import RunData, data_path, save_data, spread_words

ROOT = Path(__file__).resolve().parent.parent
TEXT = """# Высокоточный транскрипт | встреча.m4a | v3_e2e_rnnt

[00:00:01] Ведущий: Добрый день. Как прошла неделя?

[00:00:05] Гость: Хорошо. Ездили на дачу. А вы как?

[00:00:12] Ведущий: Тоже неплохо.

[00:00:15] Гость: Мы посадили яблоню и сливу.
"""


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


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        for patch in (
            mock.patch.dict(os.environ, {"A2T_HOME": str(self.dir / "home")}),
            mock.patch.object(api, "load_settings", return_value={}),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.audio = self.dir / "встреча.m4a"
        self.audio.write_bytes(b"x")
        self.txt = self.dir / "встреча_high_accuracy.txt"
        self.txt.write_text(TEXT, encoding="utf-8", newline="\n")
        dacha = ("хорошо ездили на реку а вы как", "Хорошо, ездили на реку. А вы как?")
        save_data(
            data_path(self.txt),
            RunData(
                audio="встреча.m4a",
                models={"primary": "v3_e2e_rnnt", "verify": "v3_e2e_ctc", "third": "v4_rnnt"},
                chunks=[
                    chunk(1, 5, "Добрый день. Как прошла неделя?"),
                    chunk(5, 12, "Хорошо. Ездили на дачу. А вы как?", *dacha),
                    chunk(12, 15, "Тоже неплохо."),
                    chunk(15, 19, "Мы посадили яблоню и сливу."),
                    chunk(20, 24, "Потом пошёл сильный дождь."),
                ],
            ),
        )

    def call(self, name, **arguments):
        return api.find_command(name).call(arguments)

    def revision(self):
        return self.call("read", path=str(self.txt)).split("ревизия ")[1].split(" ")[0]


class ReadingTests(Case):
    def test_overview_tells_what_to_check(self):
        out = self.call("overview", path=str(self.audio))
        self.assertIn("Гость: реплик 2, слов 12", out)
        self.assertIn("услышали не то, что в тексте: 2 (", out)
        self.assertIn("хотя модели их слышали: 1 (lost)", out)
        self.assertIn(str(self.audio.resolve()), out)

    def test_read_by_time_and_with_variants(self):
        out = self.call("read", path=str(self.txt), start="00:00:06", end="00:00:13")
        self.assertEqual([line[:1] for line in out.splitlines()[1:]], ["2", "3"])
        out = self.call("read", path=str(self.txt), only="disputed")
        self.assertIn("{дачу.|C3 R4: реку", out)
        self.assertEqual(len(out.splitlines()), 3)
        out = self.call("read", path=str(self.txt), max_chars="1")
        self.assertIn("1 00:00:01 Ведущий: Добрый день.", out)
        with self.assertRaisesRegex(ApiError, "1–4"):
            self.call("read", path=str(self.txt), first=9)

    def test_lost_phrase_has_time_and_place(self):
        out = self.call("lost", path=str(self.txt))
        self.assertIn("00:00:20", out)
        self.assertIn("после реплики 4", out)
        self.assertIn("сильный дождь", out)

    def test_search_ignores_case_and_yo(self):
        out = self.call("search", query="ЯБЛОНЮ", path=str(self.dir))
        self.assertIn("4 00:00:15 Гость:", out)
        self.assertIn("не найдено", self.call("search", query="груша", path=str(self.txt)))
        with self.assertRaisesRegex(ApiError, "регулярном"):
            self.call("search", query="(", regex=True, path=str(self.txt))

    def test_find_lists_roles(self):
        out = self.call("find", folder=str(self.dir))
        self.assertIn("4 реплик", out)
        self.assertIn("Ведущий, Гость · есть данные моделей", out)

    def test_transcript_without_model_data_is_still_readable(self):
        data_path(self.txt).unlink()
        self.assertIn("Данных моделей нет", self.call("overview", path=str(self.txt)))
        with self.assertRaisesRegex(ApiError, "opinion"):
            self.call("read", path=str(self.txt), only="disputed")


class ListenTests(Case):
    def test_same_answers_are_merged(self):
        heard = [
            {"model": "v3_e2e_rnnt", "mode": "plain", "text": "Ездили на дачу."},
            {"model": "v3_e2e_rnnt", "mode": "loud", "text": "ездили на дачу"},
            {"model": "large-v3", "mode": "loud", "text": "Ездили на реку."},
        ]
        words = [["Ездили", 65.0, 65.4]]
        with mock.patch(
            "a2t_lib.listener.listen",
            return_value=[{"start": 4.6, "end": 13, "heard": heard, "words": words}],
        ) as run:
            out = self.call("listen", path=str(self.txt), at="2", words=True)
        self.assertIn("2 00:00:05 Гость:", out)
        self.assertIn("  R3 R3+: Ездили на дачу.", out)
        self.assertIn("  W+: Ездили на реку.", out)
        self.assertIn("Ездили@1:05.0", out)
        ((start, end),) = run.call_args.args[1]
        self.assertLess(start, 5)
        self.assertGreater(end, 12)

    def test_places_are_checked(self):
        for at, reason in (
            ([], "Укажите at"),
            (["00:01"], "промежуток"),
            (["00:10-00:05"], "раньше начала"),
            (["00:00-00:09:00"], "5 минут"),
        ):
            with self.assertRaisesRegex(ApiError, reason):
                self.call("listen", path=str(self.txt), at=at)


class WritingTests(Case):
    def test_edit_undo_and_stale_revision(self):
        old = self.revision()
        edits = [{"op": "replace", "n": 2, "find": "на дачу", "replace": "на реку вдвоём"}]
        self.assertIn(
            "Проверка без записи",
            self.call("edit", path=str(self.txt), revision=old, edits=edits, dry_run=True),
        )
        out = self.call("edit", path=str(self.txt), revision=old, edits=json.dumps(edits))
        self.assertIn("2 00:00:05 Гость: Хорошо. Ездили на реку вдвоём.", out)
        self.assertIn("не слышала ни одна модель — «вдвоём.»", out)
        with self.assertRaisesRegex(ValueError, "устарела"):
            self.call("edit", path=str(self.txt), revision=old, edits=edits)
        self.assertIn(f"ревизия {old}", self.call("undo", path=str(self.txt)))

    def test_export_formats(self):
        for kind in api.EXPORT_FORMATS:
            out = self.dir / f"итог.{kind}"
            self.call("export", path=str(self.txt), format=kind, out=str(out))
            self.assertGreater(out.stat().st_size, 0)
        rows = json.loads((self.dir / "итог.json").read_text("utf-8"))
        self.assertEqual((rows[1]["n"], rows[1]["speaker"]), (2, "Гость"))
        with self.assertRaisesRegex(ApiError, "overwrite"):
            self.call("export", path=str(self.txt), out=str(self.dir / "итог.docx"))

    def test_check_report(self):
        report = self.dir / "отчёт.txt"
        report.write_text(
            "Гость рассказал, что ездили на дачу, всё хорошо. «Мы построили новую баню».", "utf-8"
        )
        out = self.call("check_report", path=str(self.txt), report=str(report))
        self.assertIn("реплик 1:\n  4 00:00:15 Гость", out)
        self.assertIn("построили", out)


class StartTests(Case):
    def setUp(self):
        super().setUp()
        self.started = []

        def start(kind, params, *, title):
            self.started.append((kind, params))
            return {"id": "7", "title": title}

        for patch in (
            mock.patch.object(api.jobs, "start", start),
            mock.patch.object(api, "engine_problem", return_value=""),
            mock.patch.object(api, "package_problem", return_value=""),
            mock.patch.object(api, "missing_models", return_value=[]),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_finished_transcript_is_not_overwritten_silently(self):
        with self.assertRaisesRegex(ApiError, "overwrite=true"):
            self.call("transcribe", audio=[str(self.audio)])
        out = self.call(
            "transcribe",
            audio=str(self.audio),
            overwrite=True,
            speakers=3,
            names=["Ведущий", "Гость"],
            profile="duo",
        )
        self.assertIn("jobs id=7", out)
        ((kind, params),) = self.started
        self.assertEqual((kind, params["num_speakers"], params["voters"]), ("transcribe", 3, []))
        self.assertEqual(params["speaker_names"], ["Ведущий", "Гость"])

    def test_folder_and_wrong_values(self):
        other = self.dir / "записи"
        other.mkdir()
        (other / "б.mp3").write_bytes(b"x")
        (other / "а.ogg").write_bytes(b"x")
        self.call("transcribe", audio=[str(other)])
        self.assertEqual([Path(p).name for p in self.started[0][1]["audio"]], ["а.ogg", "б.mp3"])
        for arguments, reason in (
            ({"profile": "лучший"}, "одно из"),
            ({"speakers": "много"}, "speakers"),
            ({"primary": "v9"}, "Нет модели"),
            ({"скорость": 1}, "нет параметров"),
        ):
            with self.assertRaisesRegex(ApiError, reason):
                self.call("transcribe", audio=[str(other)], **arguments)

    def test_model_does_not_vote_twice(self):
        voters = ["v3_e2e_ctc", "v4_ctc", "v4_ctc"]
        self.call("transcribe", audio=[str(self.audio)], overwrite=True, voters=voters)
        self.assertEqual(self.started[0][1]["voters"], ["v4_ctc"])
        with self.assertRaisesRegex(ApiError, "не больше 2"):
            self.call(
                "transcribe",
                audio=[str(self.audio)],
                overwrite=True,
                voters=["v4_ctc", "v4_rnnt", "multilingual_v2_rnnt"],
            )

    def test_choice_from_the_window_is_the_default(self):
        own = self.dir / "own.ckpt"
        own.write_bytes(b"x")
        saved = {"profile": "duo", "primary_model": str(own)}
        with mock.patch.object(api, "load_settings", return_value=saved):
            self.call("transcribe", audio=[str(self.audio)], overwrite=True)
        saved = {"profile": "custom", "primary_model": "v4_rnnt", "verify_model": "v3_e2e_ctc"}
        with mock.patch.object(api, "load_settings", return_value=saved):
            self.call("transcribe", audio=[str(self.audio)], overwrite=True)
            self.assertIn("свой набор", api.status())
        first, second = (params for _kind, params in self.started)
        self.assertEqual((first["primary"], first["voters"]), (str(own), []))
        self.assertEqual((second["primary"], second["verify"]), ("v4_rnnt", "v3_e2e_ctc"))

    def test_speakers_needs_recognition_data(self):
        self.assertIn("jobs id=7", self.call("speakers", path=str(self.txt), speakers="3"))
        data_path(self.txt).unlink()
        with self.assertRaisesRegex(ApiError, "transcribe"):
            self.call("speakers", path=str(self.txt), speakers="3")

    def test_opinion_and_models(self):
        self.call("opinion", path=str(self.txt), model="v4_ctc")
        self.assertEqual(self.started[-1][1]["model"], "v4_ctc")
        with self.assertRaisesRegex(ApiError, "не подходит"):
            self.call("opinion", path=str(self.txt), model="pyannote")
        self.assertIn("уже скачаны", self.call("models", download=["v4_ctc"]))


class StatusTests(Case):
    def test_status_says_whether_card_is_free(self):
        with (
            mock.patch("a2t_lib.hardware.gpu_load", return_value=GpuLoad(80, 9000, 16376)),
            mock.patch("a2t_lib.listener.loaded_models", return_value=["Whisper"]),
        ):
            out = self.call("status")
        self.assertIn("занята", out)
        self.assertIn("max (по умолчанию)", out)
        self.assertIn("release=true", out)

    def test_memory_is_released_without_naming_a_file(self):
        with mock.patch("a2t_lib.listener.stop", return_value=True):
            self.assertIn("освобождена", self.call("listen", release=True))
        with self.assertRaisesRegex(ApiError, "укажите path"):
            self.call("listen", at=["1"])

    def test_jobs_list_and_details(self):
        self.assertEqual(self.call("jobs"), "Заданий ещё не было.")
        job = api.jobs.start("transcribe", {}, title="встреча.m4a", spawn=False)
        self.assertIn("Расшифровка · встреча.m4a · в очереди", self.call("jobs"))
        self.assertIn(job["id"], self.call("jobs", id=job["id"], cancel=True))
        with self.assertRaisesRegex(ApiError, "id"):
            self.call("jobs", cancel=True)


class RegistryTests(unittest.TestCase):
    def test_descriptions_fit_client_limits(self):
        self.assertLess(len(api.INSTRUCTIONS), 4_000)
        for command in api.COMMANDS:
            self.assertLess(len(command.help), 2_000, command.name)
            json.dumps(command.schema())
            for param in command.params:
                self.assertTrue(param.help, f"{command.name}.{param.name}")

    def test_cli_accepts_every_command(self):
        parser = a2t.build_parser()
        for command in api.COMMANDS:
            with self.assertRaises(SystemExit) as stop, mock.patch("sys.stdout", io.StringIO()):
                parser.parse_args([command.name, "--help"])
            self.assertEqual(stop.exception.code, 0)
        parsed = parser.parse_args(["edit", "a.txt", "--revision", "x", "--edits", '[{"op":1}]'])
        self.assertEqual(parsed.edits, [{"op": 1}])
        parsed = parser.parse_args(["transcribe", "a.m4a", "b.m4a", "--no-diarize"])
        self.assertEqual((parsed.audio, parsed.diarize), (["a.m4a", "b.m4a"], False))

    def test_file_is_written_without_a_flag(self):
        parse = a2t.build_parser().parse_args
        self.assertEqual(parse(["listen", "встреча.wav", "--at", "1", "2"]).path, "встреча.wav")
        self.assertTrue(parse(["listen", "--release"]).release)
        self.assertEqual(parse(["search", "отпуск", "--path", "work"]).path, "work")


class McpTests(Case):
    def talk(self, *messages):
        output = io.BytesIO()
        server = mcp_server.Server(output)
        for message in messages:
            line = message if isinstance(message, bytes) else json.dumps(message).encode()
            if thread := server.handle(line):
                thread.join(10)
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_handshake_and_tools(self):
        hello = {"protocolVersion": "2025-06-18"}
        first, second, third = self.talk(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": hello},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "ping"},
        )
        self.assertEqual(first["result"]["protocolVersion"], "2025-06-18")
        self.assertIn("tools", first["result"]["capabilities"])
        self.assertEqual(len(second["result"]["tools"]), len(api.COMMANDS))
        self.assertEqual(third["result"], {})

    def test_call_and_errors(self):
        arguments = {"path": str(self.txt), "first": 1, "last": 1}
        good, bad, unknown, broken = self.talk(
            {"id": 1, "method": "tools/call", "params": {"name": "read", "arguments": arguments}},
            {"id": 2, "method": "tools/call", "params": {"name": "read", "arguments": {}}},
            {"id": 3, "method": "resources/list"},
            b"{",
        )
        self.assertIn("Добрый день", good["result"]["content"][0]["text"])
        self.assertFalse(good["result"]["isError"])
        self.assertTrue(bad["result"]["isError"])
        self.assertIn("path", bad["result"]["content"][0]["text"])
        self.assertEqual(unknown["error"]["code"], mcp_server.METHOD_NOT_FOUND)
        self.assertEqual(broken["error"]["code"], mcp_server.PARSE_ERROR)

    def test_real_server_writes_only_protocol(self):
        messages = [
            {"id": 1, "method": "initialize", "params": {}},
            {
                "id": 2,
                "method": "tools/call",
                "params": {"name": "read", "arguments": {"path": str(self.txt)}},
            },
        ]
        done = subprocess.run(
            [sys.executable, str(ROOT / "a2t.py"), "mcp"],
            input="".join(json.dumps(m) + "\n" for m in messages).encode(),
            capture_output=True,
            timeout=60,
        )
        answers = [json.loads(line) for line in done.stdout.decode("utf-8").splitlines()]
        self.assertEqual([a["id"] for a in answers], [1, 2], done.stderr)
        self.assertIn("Ездили на дачу", answers[1]["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
