# © Artur Czarnecki. All rights reserved.

"""A boundary that its owner never closed must not keep the interpreter alive."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXIT_TIMEOUT_SECONDS = 120

_PREAMBLE = """
import threading
import time

from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
)
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)

identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value="exit-tool")
policy = DependencyConcurrencyPolicy(max_concurrent_calls=1, overload_mode=DependencyConcurrencyOverloadMode.REJECT)
boundary = DependencyAttemptExecutionBoundary(LocalDependencyConcurrencyAdmission({identity: policy}))
request = DependencyConcurrencyAdmissionRequest(dependency=identity, tenant_id=None)
"""


def _run_without_close(body: str) -> subprocess.CompletedProcess[str]:
    script = _PREAMBLE + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=_EXIT_TIMEOUT_SECONDS,
        check=False,
    )


def test_process_exits_when_the_boundary_is_never_closed() -> None:
    completed = _run_without_close(
        """
        boundary.complete_direct(boundary.acquire(request))
        print("main finished")
        """,
    )

    assert completed.returncode == 0, completed.stderr
    assert "main finished" in completed.stdout


def test_exit_waits_for_an_attempt_still_running_after_the_main_thread() -> None:
    completed = _run_without_close(
        """
        handle = boundary.acquire(request)

        def finish_late() -> None:
            time.sleep(1.0)
            boundary.complete_direct(handle)
            print("attempt released")

        threading.Thread(target=finish_late).start()
        """,
    )

    assert completed.returncode == 0, completed.stderr
    assert "attempt released" in completed.stdout
    assert completed.stderr == ""
