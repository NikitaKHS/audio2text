"""Сервер MCP поверх a2t_lib.api: другие программы вызывают те же команды, что и терминал.

Обмен идёт через стандартный ввод и вывод, по одному JSON в строке; сеть не используется.
Посторонний вывод (предупреждения библиотек, print) уходит в stderr и протокол не портит.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, BinaryIO

from a2t_lib import api
from a2t_lib.workspace import PROJECT_ROOT

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
PARSE_ERROR = -32700


def tool_list() -> list[dict[str, Any]]:
    return [
        {
            "name": command.name,
            "title": command.title,
            "description": command.help,
            "inputSchema": command.schema(),
            "annotations": {
                "title": command.title,
                "readOnlyHint": command.read_only,
                "destructiveHint": command.destructive,
                "openWorldHint": False,
            },
        }
        for command in api.COMMANDS
    ]


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        text = api.find_command(name).call(arguments)
        failed = False
    except api.EXPECTED_ERRORS as exc:
        text, failed = f"Ошибка: {str(exc).strip() or type(exc).__name__}", True
    except Exception as exc:
        text, failed = f"Ошибка: {type(exc).__name__}: {exc}", True
    return {"content": [{"type": "text", "text": text}], "isError": failed}


class Server:
    def __init__(self, output: BinaryIO) -> None:
        self._output = output
        self._lock = threading.Lock()

    def send(self, message: dict[str, Any]) -> None:
        line = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False).encode("utf-8")
        with self._lock:
            self._output.write(line + b"\n")
            self._output.flush()

    def _fail(self, identifier: Any, code: int, text: str) -> None:
        self.send({"id": identifier, "error": {"code": code, "message": text}})

    def _call(self, identifier: Any, params: dict[str, Any]) -> None:
        result = call_tool(str(params.get("name", "")), dict(params.get("arguments") or {}))
        self.send({"id": identifier, "result": result})

    def handle(self, line: bytes) -> threading.Thread | None:
        """Отвечает на одно сообщение; долгий вызов идёт в потоке и не блокирует ping."""
        try:
            message = json.loads(line.decode("utf-8"))
        except ValueError:
            self._fail(None, PARSE_ERROR, "Некорректный JSON")
            return None
        if not isinstance(message, dict) or "method" not in message or "id" not in message:
            return None  # уведомления и ответы клиента
        identifier, method = message["id"], message["method"]
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        if method == "initialize":
            wanted = params.get("protocolVersion")
            self.send(
                {
                    "id": identifier,
                    "result": {
                        "protocolVersion": wanted if wanted in PROTOCOLS else PROTOCOLS[0],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "audio2text", "version": api.VERSION},
                        "instructions": api.INSTRUCTIONS,
                    },
                }
            )
        elif method == "ping":
            self.send({"id": identifier, "result": {}})
        elif method == "tools/list":
            self.send({"id": identifier, "result": {"tools": tool_list()}})
        elif method == "tools/call":
            if not params.get("name"):
                self._fail(identifier, INVALID_PARAMS, "Не указано имя команды")
                return None
            thread = threading.Thread(target=self._call, args=(identifier, params), daemon=True)
            thread.start()
            return thread
        else:
            self._fail(identifier, METHOD_NOT_FOUND, f"Метод {method} не поддерживается")
        return None


def serve() -> int:
    # Протокол получает собственную копию вывода, а обычный stdout перенаправляется в stderr.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    # Относительные пути — от папки, открытой в клиенте, иначе от папки программы.
    folder = Path(os.environ.get("CLAUDE_PROJECT_DIR") or PROJECT_ROOT)
    os.chdir(folder if folder.is_dir() else PROJECT_ROOT)
    server = Server(output)
    running: list[threading.Thread] = []
    for line in sys.stdin.buffer:
        if line.strip() and (thread := server.handle(line)):
            running = [t for t in running if t.is_alive()] + [thread]
    # Ввод закрыт: даём начатым вызовам короткое время ответить.
    for thread in running:
        thread.join(timeout=1.0)
    return 0
