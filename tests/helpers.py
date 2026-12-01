"""Plain helper functions shared by the tests (fixtures live in conftest.py)."""

import contextlib
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from openai.types.responses import ResponseInputParam

from ergane.agent import Agent
from ergane.commands import COMMANDS
from ergane.config import Config, LocalMcpServer
from ergane.mcp_hub import McpHub
from ergane.repl import Repl
from ergane.sessions import SavedSession, SessionStore
from ergane.tools import Tool


def make_context(turns: int) -> ResponseInputParam:
    context: ResponseInputParam = []
    for i in range(turns):
        context.append({"role": "user", "content": f"question {i}"})
        context.append({"role": "assistant", "content": f"answer {i}"})
    return context


def make_config(**values) -> Config:
    # Tests spell the settings in capitals (STREAMING=False); the fields are lowercase.
    names = {name.lower(): value for name, value in values.items()}
    return Config.model_validate({"api_key": "test", "model": "gpt-4o", **names})


def run_repl(
    monkeypatch: pytest.MonkeyPatch,
    agent: Agent,
    inputs: list,
    hub: McpHub | None = None,
    store: SessionStore | None = None,
    resume: SavedSession | None = None,
) -> None:
    """Run a Repl over scripted input.

    Each entry is either a line of input or an exception that input() raises. With a
    store the conversation is saved, and `resume` is a session to continue.
    """
    lines = iter(inputs)

    def fake_input(_prompt: str) -> str:
        line = next(lines)
        if isinstance(line, BaseException):
            raise line
        return line

    monkeypatch.setattr("builtins.input", fake_input)
    Repl(agent, COMMANDS, hub=hub, store=store).run(resume=resume)


def anchor(agent: Agent, tokens: int) -> None:
    """Make the agent believe the server counted `tokens` for its context, as its model."""
    agent.context.counted = tokens
    agent.context.counted_model = agent.config.model


def tool_with(function) -> Tool:
    """A tool named read_file (the one the fake API calls) that runs `function`."""
    function.__name__ = "read_file"
    return Tool.from_function(function)


FAKE = str(Path(__file__).parent / "fake_mcp_server.py")


def fake_config(**values) -> LocalMcpServer:
    """The fake MCP server (`fake_mcp_server.py`) as a program to run."""
    return LocalMcpServer(command=sys.executable, args=[FAKE], **values)


def hanging_config(**values) -> LocalMcpServer:
    """A server that never answers: `sleep` does not speak MCP."""
    return LocalMcpServer(command="sleep", args=["30"], **values)


@contextlib.contextmanager
def background_server(
    handler: type[BaseHTTPRequestHandler],
) -> Iterator[ThreadingHTTPServer]:
    """Serve `handler` on a free local port, on a thread, until the block ends. What a
    handler reads from `server` can be set on it before the first request."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    # A short poll interval: `shutdown` waits for one, which is 0.5 s by default.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@contextlib.contextmanager
def serve_http() -> Iterator[str]:
    """Run the fake server over streamable HTTP on a free port; yield its url."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, FAKE, str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", port), 0.1).close()
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise RuntimeError("the fake HTTP server did not start")
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        process.terminate()
        process.wait(10)
