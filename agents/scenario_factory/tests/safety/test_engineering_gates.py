# © Artur Czarnecki. All rights reserved.

"""HO-4: every failed or errored gate is a violation, and so is no judgement."""

from __future__ import annotations

from pathlib import Path

from agents.scenario_factory.safety import SafetyEngineeringGates, SafetyGate, SafetyGateService

from .support import FakeScanners, blueprint, profile, reference_files, write_tree


def _violations(root: Path, *, tenant_id: str | None = None, scanners: FakeScanners | None = None, l2=profile):
    gates = SafetyEngineeringGates(SafetyGateService(runner=scanners or FakeScanners()), lambda _t, _b: l2())
    subject = blueprint()
    return gates.violations(tenant_id=tenant_id or subject.tenant_id, blueprint=subject, delivered_root=root)


def test_a_clean_tree_has_no_violation(tmp_path: Path) -> None:
    assert _violations(write_tree(tmp_path, reference_files())) == ()


def test_an_errored_gate_is_a_violation(tmp_path: Path) -> None:
    found = _violations(write_tree(tmp_path, reference_files()), scanners=FakeScanners(missing=("semgrep",)))
    assert [item.split()[0] for item in found] == [SafetyGate.SAST_SEMGREP.value]


def test_no_profile_is_a_violation(tmp_path: Path) -> None:
    found = _violations(write_tree(tmp_path, reference_files()), l2=lambda: None)
    assert [item.split()[0] for item in found] == [SafetyGate.EGRESS_DENY.value]


def test_an_unjudgeable_tree_is_a_violation(tmp_path: Path) -> None:
    assert _violations(tmp_path / "missing")


def test_another_tenant_is_a_violation(tmp_path: Path) -> None:
    assert _violations(write_tree(tmp_path, reference_files()), tenant_id="tenant-other")
