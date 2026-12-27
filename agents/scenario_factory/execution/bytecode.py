# © Artur Czarnecki. All rights reserved.

"""No compiled code of the judged tree is created or loaded while it runs.

Admission refuses compiled files inside the tree. For the run itself the interpreter and
its child processes write no bytecode and look for cached bytecode only in a new, empty
directory, so a cache planted after admission is never read.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

_ENVIRONMENT = ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")


@dataclass
class _Saved:
    dont_write_bytecode: bool
    pycache_prefix: str | None
    environment: dict[str, str | None]
    directory: tempfile.TemporaryDirectory[str]


_LOCK = threading.Lock()
_active: list[_Saved] = []
_depth = 0


@contextmanager
def no_bytecode() -> Iterator[None]:
    """Process wide, shared by overlapping runs; the last one out restores the settings."""
    global _depth
    with _LOCK:
        if _depth == 0:
            directory = tempfile.TemporaryDirectory(prefix="sfx-no-pycache-")
            _active.append(
                _Saved(
                    sys.dont_write_bytecode,
                    sys.pycache_prefix,
                    {name: os.environ.get(name) for name in _ENVIRONMENT},
                    directory,
                )
            )
            sys.dont_write_bytecode = True
            sys.pycache_prefix = directory.name
            os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
            os.environ["PYTHONPYCACHEPREFIX"] = directory.name
        _depth += 1
    try:
        yield
    finally:
        with _LOCK:
            _depth -= 1
            if _depth == 0:
                saved = _active.pop()
                sys.dont_write_bytecode = saved.dont_write_bytecode
                sys.pycache_prefix = saved.pycache_prefix
                for name, value in saved.environment.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
                saved.directory.cleanup()
