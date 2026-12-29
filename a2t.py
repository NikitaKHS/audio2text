"""Команды audio2text для терминала и MCP: python a2t.py <команда> --help.

`python a2t.py mcp` запускает сервер MCP с теми же командами (см. docs/commands.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from a2t_lib import api


def _edits(value: str) -> Any:
    """JSON прямо в аргументе, @файл или «-» — со стандартного ввода."""
    if value == "-":
        value = sys.stdin.read()
    elif value.startswith("@"):
        value = Path(value[1:]).read_text(encoding="utf-8-sig")
    try:
        return json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"некорректный JSON: {exc}") from None


def _add(parser: argparse.ArgumentParser, param: api.Param, *, first: bool) -> None:
    options: dict[str, Any] = {"help": param.help.replace("%", "%%")}
    if param.choices:
        options["choices"] = [choice for choice in param.choices if choice]
    if param.kind == "boolean":
        options["action"] = argparse.BooleanOptionalAction
    elif param.kind == "list":
        options["nargs"] = "+"
    elif param.kind == "edits":
        options["type"] = _edits
        options["help"] += " (JSON, @файл или - для стандартного ввода)"
    else:
        options["type"] = {"integer": int, "number": float}.get(param.kind, str)
    flag = f"--{param.name.replace('_', '-')}"
    # Без ключей пишутся только главные аргументы: путь, записи, запрос, номер задания.
    if param.name in ("path", "audio", "query") and param.required:
        parser.add_argument(param.name, **options)
    elif param.name in ("id", "folder") or (first and param.name == "path"):
        parser.add_argument(param.name, nargs="?", **options)
    else:
        parser.add_argument(flag, dest=param.name, required=param.required, **options)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="a2t.py", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True, metavar="команда")
    for command in api.COMMANDS:
        brief = command.help.split(". ")[0].split("\n")[0].rstrip(".:")
        sub = commands.add_parser(
            command.name,
            help=brief.replace("%", "%%"),
            description=command.help.replace("%", "%%"),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        for param in command.params:
            _add(sub, param, first=param is command.params[0])
    commands.add_parser("mcp", help="Сервер MCP с теми же командами")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    arguments = vars(build_parser().parse_args(argv))
    name = arguments.pop("command")
    if name == "mcp":
        from a2t_lib.mcp_server import serve

        return serve()
    try:
        print(api.find_command(name).call(arguments))
    except api.EXPECTED_ERRORS as exc:
        print(f"Ошибка: {str(exc).strip() or type(exc).__name__}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
