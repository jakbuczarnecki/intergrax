# © Artur Czarnecki. All rights reserved.

"""SFS-W2-03: handoff port and deterministic scaffold on REF-1.

Workspaces come from ``tempfile``: pytest ``tmp_path`` lives inside the repository, which the
adapter refuses. ``_Approvals`` is a test double of the approval authority.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from scripts.proof.scenario_architecture_conformance import validate_scenario_application_architecture

from agents.scenario_factory import contracts as c
from agents.scenario_factory.engineering import (
    SCAFFOLD_LABEL,
    SCAFFOLD_MARKER_NAME,
    ApprovalRefused,
    BlueprintRefused,
    DeterministicScaffoldAdapter,
    EngineeringHandoffPort,
    EngineeringModeNotSupported,
    ScaffoldHandoffResult,
    TenantMismatch,
    WorkspacePathTooLong,
    WorkspaceRefused,
    generated_tree_digest,
)
from agents.scenario_factory.tests.ref1_fixtures import payloads

if sys.platform == "win32":
    import _winapi

APP = "applications/invoice_matching_scenario"
AGENT_ROW = {"role": "match invoices", "lifecycle_state": "development"}


def blueprint_of_ref1(**overrides: Any) -> c.ScenarioBlueprint:
    return c.ScenarioBlueprint.sealed(**{**payloads()[c.ScenarioBlueprint], **overrides})


def _request(blueprint: c.ScenarioBlueprint, **overrides: Any) -> c.EngineeringHandoffRequest:
    fields = {
        **payloads()[c.EngineeringHandoffRequest],
        "mode": "DETERMINISTIC_SCAFFOLD",
        "sef_intent_draft": None,
        "blueprint_ref": blueprint.artifact_ref(),
        "blueprint_digest": blueprint.canonical_digest,
        "workspace_path": blueprint.workspace_path,
        **overrides,
    }
    return c.EngineeringHandoffRequest.sealed(**fields)


def _approval(blueprint: c.ScenarioBlueprint, **overrides: Any) -> c.ScenarioApprovalRef:
    fields = {
        **payloads()[c.ScenarioApprovalRef],
        "tenant_id": blueprint.tenant_id,
        "workspace_id": blueprint.workspace_id,
        "work_item_id": blueprint.work_item_id,
        "binding_id": payloads()[c.EngineeringHandoffRequest]["approval_ref"],
        "approval_kind": "BLUEPRINT_APPROVAL",
        "approved_artifact_digest": blueprint.canonical_digest,
        **overrides,
    }
    return c.ScenarioApprovalRef.sealed(**fields)


class _Approvals:
    def __init__(self, approval: c.ScenarioApprovalRef | None) -> None:
        self._approval = approval

    def resolve_approval(self, *, tenant_id: str, workspace_id: str, approval_ref: str) -> c.ScenarioApprovalRef | None:
        return self._approval


def build_package(
    workspace: Path,
    blueprint: c.ScenarioBlueprint,
    *,
    approval: c.ScenarioApprovalRef | None = None,
    tenant_id: str | None = None,
    request: c.EngineeringHandoffRequest | None = None,
) -> ScaffoldHandoffResult:
    adapter = DeterministicScaffoldAdapter(_Approvals(approval or _approval(blueprint)))
    return adapter.hand_off(
        tenant_id=tenant_id or blueprint.tenant_id,
        request=request or _request(blueprint),
        blueprint=blueprint,
        workspace_root=workspace,
    )


@pytest.fixture
def workspace() -> Iterator[Path]:
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


def test_same_blueprint_gives_same_tree_digest_in_two_directories(workspace: Path) -> None:
    blueprint = blueprint_of_ref1()
    with tempfile.TemporaryDirectory() as other:
        first = build_package(workspace, blueprint)
        second = build_package(Path(other), blueprint)

        assert first.output.generated_tree_digest == second.output.generated_tree_digest
        assert first.output.generated_tree_digest == generated_tree_digest(Path(other))
    assert first.output.package == second.output.package


def test_input_order_of_set_arrays_does_not_change_the_tree(workspace: Path) -> None:
    agents = [{"agent_id": "matcher", **AGENT_ROW}, {"agent_id": "extractor", **AGENT_ROW}]
    with tempfile.TemporaryDirectory() as other:
        first = build_package(workspace, blueprint_of_ref1(agents=agents))
        second = build_package(Path(other), blueprint_of_ref1(agents=list(reversed(agents))))

    assert first.output.generated_tree_digest == second.output.generated_tree_digest


def test_replay_into_the_same_workspace_returns_the_same_result(workspace: Path) -> None:
    blueprint = blueprint_of_ref1()

    assert build_package(workspace, blueprint) == build_package(workspace, blueprint)


def test_generated_text_is_lf_without_dates_or_machine_paths(workspace: Path) -> None:
    result = build_package(workspace, blueprint_of_ref1())

    for name in result.generated_files:
        data = (workspace / name).read_bytes()
        assert b"\r\n" not in data, name
        assert workspace.name.encode() not in data, name
        assert b".stg-" not in data, name
        assert not re.search(rb"20\d\d-\d\d-\d\d", data), name


def test_tv13_crlf_and_lf_give_different_digests(workspace: Path) -> None:
    lf, crlf = workspace / "lf", workspace / "crlf"
    for root, content in ((lf, b"a\nb\n"), (crlf, b"a\r\nb\r\n")):
        root.mkdir()
        (root / "file.py").write_bytes(content)

    assert generated_tree_digest(lf) != generated_tree_digest(crlf)


def test_tree_digest_is_cf8_of_sorted_path_digest_pairs(workspace: Path) -> None:
    (workspace / "b").mkdir()
    (workspace / "b" / "two").write_bytes(b"2")
    (workspace / "a").write_bytes(b"1")
    pairs = [[name, "sha256:" + hashlib.sha256(data).hexdigest()] for name, data in (("a", b"1"), ("b/two", b"2"))]
    expected = "sha256:" + hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()

    assert generated_tree_digest(workspace) == expected


def test_ref1_skeleton_is_conformant_and_uses_the_approved_path(workspace: Path) -> None:
    blueprint = blueprint_of_ref1()
    result = build_package(workspace, blueprint)

    report = validate_scenario_application_architecture(
        repo_root=workspace,
        scenario_slug=blueprint.scenario_slug,
        package_root=workspace / APP,
        skip_lifecycle_check=True,
    )
    assert report.ok and not report.skipped
    assert f"{APP}/manifest.py" in result.generated_files
    assert "agents/matcher/matcher_agent.py" in result.generated_files
    for name in result.generated_files:
        assert b"invoice_matching_scenario_application" not in (workspace / name).read_bytes(), name
    for name in result.generated_files:
        if name.endswith(".py"):
            compile((workspace / name).read_bytes(), name, "exec")


def test_scaffold_is_never_a_poc(workspace: Path) -> None:
    result = build_package(workspace, blueprint_of_ref1())

    assert isinstance(DeterministicScaffoldAdapter(_Approvals(None)), EngineeringHandoffPort)
    assert (result.result_label, result.is_poc) == (SCAFFOLD_LABEL, False)
    assert result.output.package.package_version.endswith("-scaffold")
    marker = json.loads((workspace / APP / SCAFFOLD_MARKER_NAME).read_bytes())
    assert (marker["result_label"], marker["is_poc"]) == (SCAFFOLD_LABEL, False)
    for claim in ({"is_poc": True}, {"result_label": "POC"}):
        with pytest.raises(ValueError):
            ScaffoldHandoffResult.model_validate({**result.model_dump(), **claim})


def test_agentic_mode_is_refused(workspace: Path) -> None:
    blueprint = blueprint_of_ref1()
    request = _request(
        blueprint,
        mode="AGENTIC_ENGINEERING",
        sef_intent_draft=payloads()[c.EngineeringHandoffRequest]["sef_intent_draft"],
    )

    with pytest.raises(EngineeringModeNotSupported):
        build_package(workspace, blueprint, request=request)
    assert not any(workspace.iterdir())


def test_unapproved_blueprint_is_refused(workspace: Path) -> None:
    blueprint = blueprint_of_ref1()
    adapter = DeterministicScaffoldAdapter(_Approvals(None))

    with pytest.raises(ApprovalRefused):
        adapter.hand_off(
            tenant_id=blueprint.tenant_id,
            request=_request(blueprint),
            blueprint=blueprint,
            workspace_root=workspace,
        )
    assert not any(workspace.iterdir())


@pytest.mark.parametrize(
    "override",
    [
        {"approved_artifact_digest": "sha256:" + "0" * 64},
        {"approval_kind": "DOSSIER_EXPORT"},
        {"binding_id": "other-binding"},
        {"work_item_id": "other-item"},
    ],
)
def test_approval_that_does_not_cover_this_blueprint_is_refused(workspace: Path, override: dict[str, str]) -> None:
    blueprint = blueprint_of_ref1()

    with pytest.raises(ApprovalRefused):
        build_package(workspace, blueprint, approval=_approval(blueprint, **override))
    assert not any(workspace.iterdir())


def test_blueprint_changed_after_approval_is_refused(workspace: Path) -> None:
    approved = blueprint_of_ref1()
    changed = blueprint_of_ref1(authority_level="L2" if approved.authority_level != "L2" else "L1")

    with pytest.raises(ApprovalRefused):
        build_package(workspace, changed, approval=_approval(approved))
    with pytest.raises(BlueprintRefused):
        build_package(workspace, changed, approval=_approval(approved), request=_request(approved))
    tampered = approved.model_copy(update={"scenario_slug": "other"})
    with pytest.raises(BlueprintRefused):
        build_package(workspace, tampered, approval=_approval(approved), request=_request(approved))
    assert not any(workspace.iterdir())


@pytest.mark.parametrize("agent_id", ["../escape", "a/b", "intergrax", "class", "Matcher"])
def test_agent_id_that_is_not_a_safe_package_name_is_refused(workspace: Path, agent_id: str) -> None:
    try:
        blueprint = blueprint_of_ref1(agents=[{"agent_id": agent_id, **AGENT_ROW}])
    except ValueError:
        return  # the contract already refuses it
    with pytest.raises(BlueprintRefused):
        build_package(workspace, blueprint)
    assert not any(workspace.iterdir())


def test_workspace_inside_the_repository_is_refused() -> None:
    with pytest.raises(WorkspaceRefused):
        build_package(Path(__file__).resolve().parent, blueprint_of_ref1())


def test_relative_or_missing_workspace_is_refused(workspace: Path) -> None:
    for root in (Path("relative"), workspace / "missing"):
        with pytest.raises(WorkspaceRefused):
            build_package(root, blueprint_of_ref1())


@pytest.mark.skipif(os.name != "nt", reason="the path limit is a Windows rule")
@pytest.mark.parametrize("depth", [180, 250])
def test_too_deep_workspace_is_refused_with_the_path_limit(workspace: Path, depth: int) -> None:
    deep = workspace / ("x" * max(1, depth - len(str(workspace)) - 1))
    if depth < 248:
        deep.mkdir()

    with pytest.raises(WorkspacePathTooLong):
        build_package(deep, blueprint_of_ref1())


def _link_directory(link: Path, target: Path) -> None:
    """A junction on Windows (no privilege needed), a symlink elsewhere."""
    if sys.platform == "win32":
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_workspace_escape_through_a_link_is_refused(workspace: Path) -> None:
    with tempfile.TemporaryDirectory() as outside:
        _link_directory(workspace / "applications", Path(outside))
        with pytest.raises(WorkspaceRefused):
            build_package(workspace, blueprint_of_ref1())
        assert not any(Path(outside).iterdir())


def test_different_existing_content_is_never_overwritten(workspace: Path) -> None:
    blueprint = blueprint_of_ref1()
    build_package(workspace, blueprint)
    edited = workspace / APP / "manifest.py"
    edited.write_bytes(b"# hand edited\n")

    with pytest.raises(WorkspaceRefused):
        build_package(workspace, blueprint)
    assert edited.read_bytes() == b"# hand edited\n"


def test_tenant_isolation(workspace: Path) -> None:
    blueprint = blueprint_of_ref1()

    with pytest.raises(TenantMismatch):
        build_package(workspace, blueprint, tenant_id="tenant-other")
    with pytest.raises(TenantMismatch):
        build_package(workspace, blueprint, request=_request(blueprint, tenant_id="tenant-other"))
    with pytest.raises(TenantMismatch):
        build_package(workspace, blueprint, approval=_approval(blueprint, tenant_id="tenant-other"))
    assert not any(workspace.iterdir())
