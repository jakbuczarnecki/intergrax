"""EC-15: evidence reuse is allowed only when every input is shown equal."""

from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import pytest
from scripts.qualification import ec_evidence_reuse as reuse

pytestmark = pytest.mark.unit

_ENV = "Windows-AMD64-py3.12.0"
_PROBE = reuse.Probe(
    probe_id="WB00",
    revision="a" * 40,
    command="uv run pytest tests/x.py",
    preregistered_sha256=reuse.command_sha256("uv run pytest tests/x.py"),
    environment=_ENV,
    findings=(),
)


def _classify(probe: reuse.Probe = _PROBE, **kwargs: object) -> str:
    arguments: dict[str, object] = {"changed": [], "reexecution": None, "environment": _ENV}
    arguments.update(kwargs)
    return reuse.classify(probe, **arguments)[0]  # type: ignore[arg-type]


def test_reused_only_when_everything_is_equal() -> None:
    assert _classify() == "REUSED"


def test_changed_input_invalidates() -> None:
    assert _classify(changed=["intergrax/runtime/x.py"]) == "INVALIDATED"


@pytest.mark.parametrize(
    "probe",
    [
        dataclasses.replace(_PROBE, environment=None),
        dataclasses.replace(_PROBE, command="uv run pytest tests/y.py"),
    ],
)
def test_doubt_requires_revalidation(probe: reuse.Probe) -> None:
    assert _classify(probe) == "REVALIDATION_REQUIRED"


def test_change_outside_the_input_roots_requires_revalidation() -> None:
    assert _classify(changed=["docs/record.json"]) == "REVALIDATION_REQUIRED"


def test_timeout_is_not_a_reexecution() -> None:
    assert _classify(reexecution={"exit_code": "TIMEOUT"}) == "REVALIDATION_REQUIRED"


def test_reexecution_of_an_unpreregistered_command_requires_revalidation() -> None:
    probe = dataclasses.replace(_PROBE, command="uv run pytest tests/y.py")
    result = {"exit_code": 0, "command_sha256": reuse.command_sha256(probe.command)}
    assert _classify(probe, reexecution=result) == "REVALIDATION_REQUIRED"


@pytest.mark.parametrize(
    ("digest", "expected_reason"),
    [
        ({}, "records no command digest"),
        ({"command_sha256": ""}, "records no command digest"),
        ({"command_sha256": reuse.command_sha256("uv run pytest tests/y.py")}, "another command"),
    ],
)
def test_result_without_a_matching_command_digest_requires_revalidation(
    digest: dict[str, object], expected_reason: str
) -> None:
    disposition, reason = reuse.classify(_PROBE, changed=[], reexecution={"exit_code": 0, **digest}, environment=_ENV)
    assert disposition == "REVALIDATION_REQUIRED"
    assert expected_reason in reason


def test_reuse_without_a_preregistered_digest_requires_revalidation() -> None:
    assert _classify(dataclasses.replace(_PROBE, preregistered_sha256="")) == "REVALIDATION_REQUIRED"


def test_uncomparable_revision_requires_revalidation() -> None:
    assert _classify(changed=None) == "REVALIDATION_REQUIRED"
    assert reuse.changed_paths(reuse.ROOT, "0" * 40, "HEAD") is None


def test_reexecution_is_reported_with_its_exit_code() -> None:
    result = {"exit_code": 1, "command_sha256": _PROBE.preregistered_sha256}
    disposition, reason = reuse.classify(_PROBE, changed=["x"], reexecution=result, environment=_ENV)
    assert disposition == "REEXECUTED"
    assert "exit code 1" in reason


def test_results_of_another_revision_are_not_carried_over() -> None:
    results = {"revision": "b" * 40, "probes": [{"probe_id": "WB01", "exit_code": 0}]}
    rows = reuse.classify_all(reuse.ROOT, reuse._git(reuse.ROOT, "rev-parse", "HEAD").stdout.strip(), results)
    workstreams = {f"WB{number:02d}" for number in range(1, 13)}
    w2_items = {f"W2-{number:02d}" for number in range(1, 14)}
    assert sorted(row["probe_id"] for row in rows) == sorted(workstreams | w2_items)
    assert all(row["disposition"] != "REEXECUTED" for row in rows)


@pytest.mark.parametrize("result", [{}, {"exit_code": True}, {"exit_code": None}])
def test_result_without_an_integer_exit_code_requires_revalidation(result: dict[str, object]) -> None:
    assert _classify(reexecution=result) == "REVALIDATION_REQUIRED"


def test_dirty_tree_is_an_input_change(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return reuse._git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", *args).stdout.strip()

    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    assert reuse.uncommitted_paths(tmp_path) == []
    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "new.py").write_text("y = 1\n", encoding="utf-8")
    assert sorted(reuse.uncommitted_paths(tmp_path)) == ["a.py", "new.py"]


def test_timeout_stops_the_whole_process_tree(tmp_path: Path) -> None:
    marker = tmp_path / "grandchild-survived"
    grandchild = f"import pathlib, time; time.sleep(4); pathlib.Path({str(marker)!r}).touch()"
    parent = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {grandchild!r}]); time.sleep(60)"
    with (tmp_path / "log").open("w", encoding="utf-8") as stream:
        assert reuse.run_bounded([sys.executable, "-c", parent], tmp_path, stream, timeout=2) == "TIMEOUT"
    time.sleep(5)
    assert not marker.exists()
