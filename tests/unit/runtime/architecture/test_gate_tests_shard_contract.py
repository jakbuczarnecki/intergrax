# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08: the sharded ``gate-tests`` job runs exactly ``tests/unit`` once (no overlap, no gap)."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[4]
_UNIT = "tests/unit"
_SHARD_JOB = "gate-tests-shard"
_DIAGNOSTIC_STEPS = (
    "Durable diagnostics deterministic gate",
    "Diagnostic concurrency deterministic gate",
    "Diagnostics observability hardening gate (HARDEN-3C-3E)",
)


def _jobs() -> dict[str, Any]:
    text = (_ROOT / ".github" / "workflows" / "unit-tests.yml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["jobs"]


def _shards() -> list[dict[str, str]]:
    return list(_jobs()[_SHARD_JOB]["strategy"]["matrix"]["include"])


def _selects(shard: dict[str, str], path: str) -> bool:
    targets = shlex.split(shard["targets"])
    ignored = [token.split("=", 1)[1] for token in shlex.split(shard["ignores"]) if token.startswith("--ignore=")]

    def under(base: str) -> bool:
        return path == base or path.startswith(base + "/")

    return any(under(t) for t in targets) and not any(under(i) for i in ignored)


def _test_files() -> list[str]:
    return sorted(p.relative_to(_ROOT).as_posix() for p in (_ROOT / _UNIT).rglob("test_*.py"))


def test_every_unit_test_file_is_in_exactly_one_shard() -> None:
    shards = _shards()
    gaps: list[str] = []
    overlaps: list[str] = []
    for path in _test_files():
        count = sum(_selects(shard, path) for shard in shards)
        if count == 0:
            gaps.append(path)
        elif count > 1:
            overlaps.append(path)
    assert not gaps, f"test files in no shard: {gaps[:10]}"
    assert not overlaps, f"test files in more than one shard: {overlaps[:10]}"


def test_a_new_directory_falls_into_the_rest_shard_not_into_a_gap() -> None:
    shards = _shards()
    probe = f"{_UNIT}/zz_new_directory_not_yet_sharded/test_probe.py"
    owners = [shard["shard"] for shard in shards if _selects(shard, probe)]
    assert owners == ["rest"]


def test_rest_shard_ignores_exactly_the_directories_of_the_other_shards() -> None:
    shards = _shards()
    rest = [shard for shard in shards if shard["shard"] == "rest"]
    assert len(rest) == 1
    assert shlex.split(rest[0]["targets"]) == [_UNIT]
    claimed = [t for shard in shards if shard is not rest[0] for t in shlex.split(shard["targets"])]
    assert len(claimed) == len(set(claimed)), "a path is claimed by two shards"
    # A path inside another claimed directory (a sub-split) is already covered by that directory's ignore.
    outermost = sorted(t for t in claimed if not any(t.startswith(other + "/") for other in claimed))
    ignored = sorted(token.split("=", 1)[1] for token in shlex.split(rest[0]["ignores"]))
    assert ignored == outermost
    for target in claimed:
        assert (_ROOT / target).exists(), f"shard target does not exist: {target}"
        assert target.startswith(_UNIT + "/")
    for shard in shards:
        for token in shlex.split(shard["ignores"]):
            path = token.removeprefix("--ignore=")
            assert token.startswith("--ignore=") and (_ROOT / path).exists(), f"stale shard ignore: {token}"


def test_shard_names_are_unique_and_each_shard_keeps_the_15_minute_limit() -> None:
    names = [shard["shard"] for shard in _shards()]
    assert len(names) == len(set(names))
    assert _jobs()[_SHARD_JOB]["timeout-minutes"] == 15
    assert _jobs()[_SHARD_JOB]["strategy"]["fail-fast"] is False


def test_shard_step_runs_the_gate_marker_on_its_targets() -> None:
    steps = {step.get("name"): step for step in _jobs()[_SHARD_JOB]["steps"]}
    run = steps["Full unit regression gate"]["run"]
    assert "${{ matrix.targets }}" in run
    assert "${{ matrix.ignores }}" in run
    assert '-m "gate and not no_ci"' in run
    assert "-n auto" in run


def test_durable_diagnostics_steps_run_once_in_the_rest_shard_only() -> None:
    steps = _jobs()[_SHARD_JOB]["steps"]
    for name in _DIAGNOSTIC_STEPS:
        matching = [step for step in steps if step.get("name") == name]
        assert len(matching) == 1
        assert matching[0]["if"] == "matrix.shard == 'rest'"
    assert not any(
        step.get("name") in _DIAGNOSTIC_STEPS
        for job_id, job in _jobs().items()
        if job_id != _SHARD_JOB
        for step in job["steps"]
    )


def test_gate_tests_job_name_aggregates_the_shards() -> None:
    jobs = _jobs()
    gate = jobs["gate-tests"]
    assert gate["needs"] == _SHARD_JOB
    assert "always()" in gate["if"]
    (step,) = gate["steps"]
    assert "needs.gate-tests-shard.result" in step["run"]
    assert "gate-tests" in jobs["gate-closeout"]["needs"]


def test_shard_checkout_is_full_history_and_extras_are_synced() -> None:
    steps = {step.get("name"): step for step in _jobs()[_SHARD_JOB]["steps"]}
    assert steps["Checkout"]["with"]["fetch-depth"] == 0
    sync = " ".join(steps["Install dependencies (CI minimal + unit cert)"]["run"].split())
    for extra in ("llm-ollama", "llm-langchain-ollama", "parsing-web", "dev-unit-cert", "integrations-postgresql"):
        assert f"--extra {extra}" in sync
    assert sync.endswith("--frozen")


def test_shard_job_provides_the_postgresql_the_qualification_tests_expect() -> None:
    service = _jobs()[_SHARD_JOB]["services"]["postgresql"]
    assert service["image"] == "postgres:16.6"
    assert service["ports"] == ["5434:5432"]
    assert service["env"]["POSTGRES_DB"] == "intergrax"
