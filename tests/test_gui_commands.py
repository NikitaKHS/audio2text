"""Страница «Команды»: строки, которые предлагает скопировать, действительно работают."""

import json
import shlex
import unittest
from pathlib import Path
from unittest.mock import patch

import a2t
from a2t_lib import gui_commands


class CommandsPageTests(unittest.TestCase):
    def test_examples_are_valid_commands(self):
        parser = a2t.build_parser()
        for line in gui_commands.EXAMPLES:
            with self.subTest(line):
                arguments = [part.strip('"') for part in shlex.split(line, posix=False)]
                self.assertEqual(parser.parse_args(arguments).command, arguments[0])

    def test_mcp_config_points_to_this_program(self):
        with patch.object(gui_commands.sys, "executable", r"C:\x\pythonw.exe"):
            server = json.loads(gui_commands.mcp_config())["mcpServers"]["audio2text"]
        self.assertEqual(server["command"], r"C:\x\python.exe")
        self.assertTrue(Path(server["args"][0]).is_file())
        self.assertEqual(server["args"][1], "mcp")

    def test_terminal_line_is_short_inside_the_program_folder(self):
        inside = gui_commands.PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"
        with patch.object(gui_commands.sys, "executable", str(inside)):
            line = gui_commands.terminal_line("jobs")
        self.assertEqual(Path(line.split(" a2t.py ")[0]), Path(".venv/Scripts/python.exe"))
        with patch.object(gui_commands.sys, "executable", r"C:\x y\python.exe"):
            self.assertEqual(
                gui_commands.terminal_line("jobs"), r'& "C:\x y\python.exe" a2t.py jobs'
            )


if __name__ == "__main__":
    unittest.main()
