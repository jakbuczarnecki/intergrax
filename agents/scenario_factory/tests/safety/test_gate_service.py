# © Artur Czarnecki. All rights reserved.

"""SFS-W2-05: the clean reference passes; any failed, missing or errored gate rejects."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agents.scenario_factory.safety import GateStatus, SafetyGate, SafetyGateService, SafetyReport, ToolOutput

from .support import AGENT_MODULE, FakeScanners, reference_files, request


def _judge(tmp_path: Path, scanners: FakeScanners, files: dict[str, bytes] | None = None) -> SafetyReport:
    return SafetyGateService(runner=scanners).judge(request(tmp_path, files or reference_files()))


def test_clean_reference_passes_every_gate(tmp_path: Path) -> None:
    report = _judge(tmp_path, FakeScanners())
    assert {r.gate: (r.status, r.findings) for r in report.results} == {g: (GateStatus.PASSED, ()) for g in SafetyGate}
    assert report.accepted
    assert all(result.tree_digest == report.tree_digest for result in report.results)


def test_an_agent_without_its_runtime_contract_override_is_rejected(tmp_path: Path) -> None:
    files = reference_files()
    override = b"    def get_contract(self) -> AgentContract:\n        return build_agent_contract()\n\n"
    assert override in files[AGENT_MODULE]
    files[AGENT_MODULE] = files[AGENT_MODULE].replace(override, b"")
    report = _judge(tmp_path, FakeScanners(), files)
    codes = [finding.code for finding in report.result_of(SafetyGate.AGENT_LIFECYCLE).findings]
    assert codes == ["sfx.safety.lifecycle.runtime_contract"]
    assert not report.accepted


def test_a_report_missing_one_gate_is_not_accepted(tmp_path: Path) -> None:
    report = _judge(tmp_path, FakeScanners())
    assert not report.model_copy(update={"results": report.results[1:]}).accepted


@pytest.mark.parametrize(
    ("tool", "gate"),
    [
        ("ruff", SafetyGate.SAST_RUFF),
        ("semgrep", SafetyGate.SAST_SEMGREP),
        ("pip-audit", SafetyGate.DEPENDENCIES),
    ],
)
def test_a_missing_tool_rejects(tmp_path: Path, tool: str, gate: SafetyGate) -> None:
    report = _judge(tmp_path, FakeScanners(missing=(tool,)))
    assert report.result_of(gate).status is GateStatus.ERRORED
    assert not report.accepted


@pytest.mark.parametrize(
    "output",
    [
        ToolOutput(2, ""),
        ToolOutput(0, "not json"),
        ToolOutput(0, '{"results": [], "errors": [{"message": "rules"}], "paths": {"scanned": []}}'),
        ToolOutput(0, '{"results": [], "errors": [], "paths": {"scanned": []}}'),
    ],
)
def test_a_broken_or_partial_semgrep_run_rejects(tmp_path: Path, output: ToolOutput) -> None:
    report = _judge(tmp_path, FakeScanners(semgrep=output))
    assert report.result_of(SafetyGate.SAST_SEMGREP).status is GateStatus.ERRORED
    assert not report.accepted


@pytest.mark.parametrize(
    "output",
    [
        ToolOutput(1, ""),  # no vulnerability database or no network
        ToolOutput(2, "{}"),
        ToolOutput(1, '{"dependencies": [], "fixes": []}'),
        ToolOutput(0, '{"dependencies": [{"name": "fastapi", "skip_reason": "not found"}], "fixes": []}'),
    ],
)
def test_pip_audit_without_an_answer_rejects(tmp_path: Path, output: ToolOutput) -> None:
    report = _judge(tmp_path, FakeScanners(pip_audit=output))
    assert report.result_of(SafetyGate.DEPENDENCIES).status is GateStatus.ERRORED
    assert not report.accepted


def test_a_crashing_gate_is_errored_not_passed(tmp_path: Path) -> None:
    class _Crash(FakeScanners):
        def locate(self, name: str) -> str | None:
            raise ValueError("boom")

    report = _judge(tmp_path, _Crash())
    assert report.result_of(SafetyGate.SAST_RUFF).status is GateStatus.ERRORED
    assert not report.accepted


@pytest.mark.parametrize("change", ["digest", "undeclared", "missing_profile"])
def test_identity_and_profile_must_match(tmp_path: Path, change: str) -> None:
    gate_request = request(tmp_path, reference_files())
    if change == "digest":
        gate_request = replace(gate_request, expected_tree_digest="sha256:" + "0" * 64)
    elif change == "undeclared":
        gate_request = replace(gate_request, declared_files=gate_request.declared_files[1:])
    else:
        gate_request = replace(gate_request, sandbox_profile=None)
    assert not SafetyGateService(runner=FakeScanners()).judge(gate_request).accepted


def test_unparseable_code_is_rejected(tmp_path: Path) -> None:
    files = reference_files() | {"agents/matcher/broken.py": b"def broken(:\n"}
    report = _judge(tmp_path, FakeScanners(), files)
    for gate in (SafetyGate.NO_SELF_ESCALATION, SafetyGate.AGENT_LIFECYCLE, SafetyGate.EGRESS_DENY):
        assert report.result_of(gate).status is GateStatus.FAILED
    assert not report.accepted
