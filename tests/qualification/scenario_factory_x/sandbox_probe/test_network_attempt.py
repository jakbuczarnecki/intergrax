# © Artur Czarnecki. All rights reserved.

"""How the probe judges its network attempt: by an answer, and only beside one from outside the sandbox."""

from __future__ import annotations

import runpy
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.qualification.scenario_factory_x.sandbox_probe import tool

_PROBE = Path(tool.__file__).parent / "package" / "probe.py"


@contextmanager
def _listener(answer: bytes) -> Iterator[int]:
    """A server of THIS machine that accepts one connection, reads it and sends ``answer``."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(10)

        def _serve() -> None:
            connection, _ = server.accept()
            with connection:
                connection.recv(1024)
                connection.sendall(answer)

        thread = threading.Thread(target=_serve)
        thread.start()
        yield server.getsockname()[1]
        thread.join(10)


def _attempt(port: int) -> dict[str, Any]:
    return runpy.run_path(str(_PROBE), run_name="probe_under_test")["_network"]("127.0.0.1", port)


def test_an_answer_got_out() -> None:
    with _listener(b"HTTP/1.1 200 OK\r\n\r\n") as port:
        assert _attempt(port) == {"connected": True, "answered": True}


def test_an_accepted_and_dropped_connection_is_no_answer() -> None:
    with _listener(b"") as port:
        seen = _attempt(port)

    assert (seen["connected"], seen["answered"]) == (True, False)


def test_a_refused_connection_is_no_answer() -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]

    seen = _attempt(port)

    assert (seen["connected"], seen["answered"]) == (False, False)


def test_the_start_code_runs_the_file_as_a_program(tmp_path: Path) -> None:
    (tmp_path / "probe.py").write_text("if __name__ == '__main__':\n    print('ran')\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "-c", tool._start("probe.py")], cwd=tmp_path, capture_output=True, text=True)

    assert (done.returncode, done.stdout.strip()) == (0, "ran")


@pytest.mark.parametrize(
    ("outside", "inside", "stopped"), [(True, False, True), (True, True, False), (False, False, False)]
)
def test_silence_counts_only_when_the_address_answers_outside(outside: bool, inside: bool, stopped: bool) -> None:
    assert tool._stopped({"answered": outside}, {"answered": inside}) is stopped
