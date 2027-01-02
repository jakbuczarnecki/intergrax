# © Artur Czarnecki. All rights reserved.
"""Publication contract: default allow on ``development`` with a minimal protected Control Plane.

The fifteen acceptance criteria of the publication reform, each proven through the guard itself (``evaluate`` and
``run_guard`` on a fake repository), never through the policy text alone:

- ordinary: merged by the agent with no review; elevated: merged by the agent after an independent review;
- operator (Control Plane): merged by the Operator only (exit 3), unless a valid Operator-signed authorization.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
from scripts.governance import agent_merge as am


def _load_guard_fixture():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(
        "agm_guard_fixture_contract", Path(__file__).with_name("test_agent_merge_guard.py")
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


G = _load_guard_fixture()
ROOT = Path(__file__).resolve().parents[3]
POLICY_TEXT = (ROOT / am.POLICY_REL).read_text(encoding="utf-8")
Q = "docs/project/maintainers/qualification/"
KNOWN_RED = f"{Q}arch_freeze_program/known_red_register.v1.json"
DEBT = f"{Q}enterprise_debt_register/register.jsonl"
EXCLUSIONS = f"{Q}enterprise_debt_register/exclusions.jsonl"
OD_REGISTER = f"{Q}ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md"


class TreeRunner(G.FakeRunner):
    """FakeRunner whose merge-base is ``base`` and whose two trees hold exactly the given files."""

    def __init__(self, pr: dict, before: dict[str, str], after: dict[str, str], **kw: object) -> None:
        super().__init__(pr, **kw)  # type: ignore[arg-type]
        self.before, self.after = before, after

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        if cmd[:2] == ["git", "merge-base"] and cmd[2] == am.BASE_REF:
            return 0, "base\n", ""
        if cmd[:2] == ["git", "show"] and ":" in cmd[2] and cmd[2].split(":", 1)[0] in ("base", G.HEAD):
            rev, path = cmd[2].split(":", 1)
            side = self.before if rev == "base" else self.after
            return (0, side[path], "") if path in side else (128, "", "missing")
        if cmd[:2] == ["git", "ls-tree"] and "--" in cmd and cmd[3] in ("base", G.HEAD):
            side = self.before if cmd[3] == "base" else self.after
            return 0, (cmd[-1] + "\n") if cmd[-1] in side else "", ""
        return super().__call__(cmd)


def verdict(
    files: Sequence[str],
    before: dict[str, str] | None = None,
    after: dict[str, str] | None = None,
    *,
    reviewed: bool = True,
    **over: object,
) -> am.Verdict:
    body = G.review_body() if reviewed else "Summary of an ordinary change."
    pr = G.make_pr(files=[{"path": p} for p in files], body=body, **over)
    runner = TreeRunner(pr, before or {}, after or {})
    return am.evaluate(runner, am.load_policy(POLICY_TEXT), pr, expect_sha=G.HEAD, session=G.MERGER)


def outcome(v: am.Verdict) -> str:
    """ordinary | elevated | operator, or the failure when an agent check fails."""
    if v.code == am.EXIT_HUMAN:
        return "operator"
    if v.code != am.EXIT_OK:
        return f"fail: {v.errors}"
    return "elevated" if v.kind == "elevated" else "ordinary"


def path_outcome(path: str) -> str:
    return outcome(verdict([path]))


# --- 1. an ordinary change in a new product directory is autonomous -------------------------------------------
NEW_PRODUCT = [
    "intergrax/new_area/engine.py",
    "analytics_lab/engine.py",
    "analytics_lab/README.md",
    "agents/new_agent/agent.py",
    "applications/new_app/main.py",
    "platform_proofs/new_proof/run.py",
    "proof_infrastructure/new_tool/x.py",
    "examples/new_example.py",
    "benchmarks/new_bench.py",
    "prompts/new_prompt.md",
    "docs/project/new_guide.md",
    "scripts/tools/new_tool.py",
    "config/new_product_setting.yaml",
]


@pytest.mark.parametrize("path", NEW_PRODUCT)
def test_c01_an_ordinary_change_in_a_new_product_directory_is_autonomous(path: str) -> None:
    v = verdict([path], reviewed=False)
    assert outcome(v) == "ordinary", v.errors
    assert v.tier == "ordinary" and not v.operator_paths


# --- 2. a runtime governance code change is autonomous after review --------------------------------------------
@pytest.mark.parametrize(
    "path", ["intergrax/runtime/governance/x.py", "intergrax/runtime/policy/x.py", "intergrax/runtime/governance/n.md"]
)
def test_c02_runtime_governance_code_is_autonomous_after_review(path: str) -> None:
    assert path_outcome(path) == "elevated"
    assert outcome(verdict([path], reviewed=False)).startswith("fail:")  # the review is what it needs, not the Operator


# --- 3. product authorization code is autonomous ---------------------------------------------------------------
PRODUCT_SECURITY = [
    "intergrax/fastapi_core/auth/x.py",
    "intergrax/fastapi_core/errors/auth.py",
    "intergrax/runtime/security/x.py",
    "intergrax/runtime/sandbox/x.py",
    "intergrax/runtime/execution/authority/x.py",
    "intergrax/core/security/x.py",
    "intergrax/identity/identity_provider_oidc.py",
    "intergrax/llm/credential_store.py",
    "intergrax/runtime/permission_model.py",
    "applications/x/secret_redaction.py",
]


@pytest.mark.parametrize("path", PRODUCT_SECURITY)
def test_c03_product_authorization_and_security_code_is_autonomous(path: str) -> None:
    assert path_outcome(path) in {"ordinary", "elevated"}


# --- 4. test infrastructure is autonomous after review ---------------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        "testing_support/fixtures/x.py",
        "testing_support/change_safety/discovery/closed_world_gates.py",
        "tests/conftest.py",
        "tests/unit/conftest.py",
        "tests/unit/governance/test_x.py",
    ],
)
def test_c04_test_infrastructure_is_autonomous_after_review(path: str) -> None:
    assert path_outcome(path) == "elevated"


# --- 5. an evidence document is never blocked for a word in its name -------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        f"{Q}arch_freeze_program/AFS_W2_06_HISTORICAL_DELEGATION_RESIDUE.md",
        f"{Q}evol_x/DELEGATION_RECORD_W3.md",
        f"{Q}mcp_server_x/MCP_X_AUTHORIZATION_RECORD.md",
        "docs/project/maintainers/permission_matrix_evidence.md",
        "docs/project/security_review_evidence.md",
        "docs/project/operator_runbook.md",
        "docs/project/docker_notes.md",
        "docs/project/decision_register_summary.md",
    ],
)
def test_c05_an_evidence_document_is_not_blocked_for_its_name(path: str) -> None:
    assert path_outcome(path) == "ordinary"


# --- 6. IIAC evidence needs no manual merge for its path alone -------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        f"{Q}iiac_evidence/EVOL-X-PCD/PCD-04/findings.json",
        f"{Q}iiac_evidence/EVOL-X-PCD/PCD_REGISTER.json",
        f"{Q}iiac_evidence/ENT-AUDIT-X/IIAC_OD_ENT_99_EVIDENCE.md",
    ],
)
def test_c06_iiac_evidence_is_not_operator_for_its_path(path: str) -> None:
    assert path_outcome(path) == "ordinary"


# --- registers: fixtures ---------------------------------------------------------------------------------------
STATUS_VALUES = {
    "FIXED": "disposition stays FIX; the nodes were run green at the SHA named in evidence_delta",
    "PROVEN-ENV": "disposition stays ENV; env_proof is PROVEN_HERE with a cited proving run",
    "NARROWED": "disposition unchanged; the set of failing nodes was re-measured and is smaller",
}


def known_red(rows: list[dict], counts: dict[str, int]) -> str:
    doc = {
        "schema": "known_red_register.v1",
        "dispositions": {"FIX": "fix it", "ENV": "environment", "OUT": "out of scope by Operator decision"},
        "status_values": STATUS_VALUES,
        "rows": rows,
        "afs_classification": {"classified_at_sha": "4c9470ddc", "counts": counts},
    }
    return json.dumps(doc, indent=2) + "\n"


KR_01 = {"id": "KR-01", "name": "a red", "disposition": "FIX", "red_class": "FIX-OPEN", "nodes": ["a::1"]}
KR_BEFORE = known_red([KR_01], {"FIX-OPEN": 1})


def kr_after(row: dict, counts: dict[str, int]) -> str:
    return known_red([KR_01, row], counts)


def jsonl(*rows: dict) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


R_1 = {
    "reg_id": "R-1",
    "record_type": "FINDING",
    "disposition": "TRIAGE_PENDING",
    "lifecycle_state": "INGESTED",
    "severity": "HIGH",
}
DEBT_BEFORE = jsonl(R_1)

OD_HEAD = "| OD_ID | Question | Decision | Date | Authority / record | Status |\n|---|---|---|---|---|---|\n"
OD_01 = "| OD-AF-01 | Scope? | Ratchet the frozen surfaces. | 2026-11-17 | packet 3 | DECIDED |\n"
OD_02 = "| OD-AF-02 | Activation line? | Not yet decided. | \u2014 | M4 | **OPEN** |\n"
OD_BEFORE = f"# Register\n\n{OD_HEAD}{OD_01}{OD_02}"


# --- 7. a new, not accepted defect in a register needs no Operator ---------------------------------------------
def test_c07_a_new_fix_row_in_the_known_red_register_is_autonomous() -> None:
    row = {"id": "KR-02", "name": "new red", "disposition": "FIX", "red_class": "FIX-OPEN", "nodes": ["b::1"]}
    after = kr_after(row, {"FIX-OPEN": 2})
    assert outcome(verdict([KNOWN_RED], {KNOWN_RED: KR_BEFORE}, {KNOWN_RED: after})) == "elevated"


def test_c07_a_new_triage_pending_debt_row_is_autonomous() -> None:
    after = jsonl(R_1, {**R_1, "reg_id": "R-2"})
    assert outcome(verdict([DEBT], {DEBT: DEBT_BEFORE}, {DEBT: after})) == "elevated"


def test_c07_confirming_a_fix_closes_a_debt_row_autonomously() -> None:
    closed = {**R_1, "disposition": "CLOSED_VERIFIED", "lifecycle_state": "CLOSED", "closure_evidence": ["run @ abc"]}
    assert outcome(verdict([DEBT], {DEBT: DEBT_BEFORE}, {DEBT: jsonl(closed)})) == "elevated"


@pytest.mark.parametrize(
    "after",
    [
        jsonl(R_1, {**R_1, "reg_id": "R-2"}),  # a newly detected defect
        jsonl({**R_1, "lifecycle_state": "TRIAGED", "disposition": "DOC_PATCH_PENDING", "next_track": "DOC_PATCH"}),
        jsonl({**R_1, "severity": "BLOCKER", "source_evidence": ["a.py@" + "0" * 40]}),  # raised, with evidence
        jsonl({**R_1, "needs_independent_audit": "yes", "closure_condition": "the test passes"}),  # criteria set
    ],
)
def test_c07_detecting_recording_and_triaging_a_defect_is_autonomous(after: str) -> None:
    assert outcome(verdict([DEBT], {DEBT: DEBT_BEFORE}, {DEBT: after})) == "elevated"


def test_c07_a_new_audit_report_is_autonomous() -> None:
    path = "docs/audit_results/2026-12-11/finding.md"
    assert outcome(verdict([path], {}, {path: "# Finding\n"})) in {"ordinary", "elevated"}


# --- 8. an unauthorized acceptance of an exception is blocked --------------------------------------------------
@pytest.mark.parametrize(
    ("row", "counts"),
    [
        ({"id": "KR-02", "name": "env", "disposition": "ENV", "red_class": "PENDING-ENV"}, {"FIX-OPEN": 1}),
        ({"id": "KR-02", "name": "out", "disposition": "OUT", "red_class": "FIX-OPEN"}, {"FIX-OPEN": 2}),
        ({"id": "KR-02", "name": "x", "disposition": "FIX", "red_class": "FIXED", "status": "FIXED"}, {}),
    ],
)
def test_c08_a_tolerated_red_added_to_the_known_red_register_is_operator(row: dict, counts: dict) -> None:
    after = kr_after(row, counts)
    assert outcome(verdict([KNOWN_RED], {KNOWN_RED: KR_BEFORE}, {KNOWN_RED: after})) == "operator"


@pytest.mark.parametrize(
    "after",
    [
        jsonl(R_1, {**R_1, "reg_id": "R-2", "disposition": "EXCEPTION_ACCEPTED"}),
        jsonl(R_1, {**R_1, "reg_id": "R-2", "record_type": "EXCEPTION"}),
        jsonl({**R_1, "lifecycle_state": "EXCEPTION_ACCEPTED"}),
        jsonl({**R_1, "disposition": "ACCEPTED_AS_STATED_RECORD_REQUIRED"}),
        jsonl({**R_1, "disposition": "DEFERRED_AS_STATED"}),
        jsonl({**R_1, "severity": "LOW"}),
        jsonl(),
        "{broken\n",
        # Review findings: an allowlist, not a denylist of accepting words.
        jsonl({**R_1, "disposition": "RISK_ACCEPTED"}),
        jsonl({**R_1, "disposition": "ACCEPTED"}),
        jsonl({**R_1, "disposition": "OUT_OF_SCOPE"}),
        jsonl({**R_1, "disposition": "CLOSED_WONTFIX"}),
        jsonl({**R_1, "lifecycle_state": "CLOSED"}),  # closed without verification or evidence
        jsonl({**R_1, "lifecycle_state": "CLOSED", "disposition": "CLOSED_VERIFIED"}),  # no closure evidence
        jsonl({**R_1, "lifecycle_state": "WITHDRAWN"}),
        jsonl({**R_1, "release_blocking": False}),  # a field outside the allowlist
        jsonl({**R_1, "next_track": "ACCEPTED_LIMITATION"}),
        jsonl({**R_1, "secondary_tracks": ["ACCEPTED_LIMITATION"]}),
        jsonl({**R_1, "accountable_person": "someone"}),  # assigned only by the Operator
        jsonl({**R_1, "record_type": "DEBT_ENTRY"}),  # re-filed
        jsonl(R_1, {**R_1, "reg_id": "R-2", "acceptance_record": "x"}),  # a new row carrying an acceptance
        # Round-2 review findings.
        jsonl({**R_1, "triage_priority": "P3"}),  # lowered from P1
        jsonl({**R_1, "triage_priority": None}),
        jsonl({**R_1, "owner_ref": "agent"}),  # taken away from the Operator
        jsonl({**R_1, "owner_ref": "OPERATOR", "owner_status": "UNCONFIRMED"}),  # the Operator row's ownership
        jsonl({**R_1, "owner_ref": "OPERATOR", "co_owner_refs": ["agent"]}),
        jsonl({**R_1, "owner_ref": "OPERATOR", "owner_raw": "agent"}),
        jsonl({**R_1, "lifecycle_state": ["CLOSED"]}),  # a malformed value fails closed, not with a crash
        jsonl({**R_1, "severity": {"x": 1}}),
    ],
)
def test_c08_accepting_lowering_or_removing_a_debt_row_is_operator(after: str) -> None:
    before = jsonl({**R_1, "triage_priority": "P1", "owner_ref": "OPERATOR"})
    assert outcome(verdict([DEBT], {DEBT: before}, {DEBT: after})) == "operator"


# An Operator ruling recorded by the agent: the row newly cites the ruling record at an exact commit.
RULING = "docs/q/enterprise_debt_register/OPERATOR_RULINGS_2026-12-20.md#r-1@" + "a" * 40
RULING_2 = "docs/q/enterprise_debt_register/OPERATOR_RULINGS_2026-12-21.md#r-1@" + "b" * 40


@pytest.mark.parametrize(
    "change",
    [
        {"disposition": "EXCEPTION_ACCEPTED", "lifecycle_state": "EXCEPTION_ACCEPTED"},
        {"disposition": "DEFERRED_AS_STATED"},
        {"severity": "LOW"},
        {"closure_condition": "a new criterion"},
        {"owner_ref": "agent"},
        {"next_track": "ACCEPTED_LIMITATION"},
        {"accepting_authority": "Operator", "exception_scope_ref": "x", "review_by_or_reopen": "2027-01-31"},
    ],
)
@pytest.mark.parametrize("ref_key", ["acceptance_record", "operator_ruling_ref"])
def test_c08_a_debt_change_citing_a_new_operator_ruling_is_elevated(change: dict, ref_key: str) -> None:
    before = jsonl({**R_1, "owner_ref": "OPERATOR", "closure_condition": "old"})
    after = jsonl({**R_1, "owner_ref": "OPERATOR", "closure_condition": "old", **change, ref_key: RULING})
    assert outcome(verdict([DEBT], {DEBT: before}, {DEBT: after})) == "elevated"


def test_c08_a_new_debt_row_citing_an_operator_ruling_is_elevated() -> None:
    after = jsonl(R_1, {**R_1, "reg_id": "R-2", "disposition": "EXCEPTION_ACCEPTED", "acceptance_record": RULING})
    assert outcome(verdict([DEBT], {DEBT: DEBT_BEFORE}, {DEBT: after})) == "elevated"


@pytest.mark.parametrize(
    ("before_row", "after_row"),
    [
        # An old citation does not cover a later change.
        ({**R_1, "acceptance_record": RULING}, {**R_1, "acceptance_record": RULING, "severity": "LOW"}),
        # Not a ruling reference: no record path, no anchor or no exact commit.
        (R_1, {**R_1, "severity": "LOW", "acceptance_record": "Operator said so"}),
        (R_1, {**R_1, "severity": "LOW", "acceptance_record": "docs/q/r.md@" + "a" * 40}),
        (R_1, {**R_1, "severity": "LOW", "acceptance_record": "docs/q/r.md#r-1@abc123"}),
        # A ruling never re-files a row, removes a citation or closes a row without verification evidence.
        (R_1, {**R_1, "record_type": "DEBT_ENTRY", "acceptance_record": RULING}),
        ({**R_1, "acceptance_record": RULING}, R_1),
        (R_1, {**R_1, "lifecycle_state": "CLOSED", "acceptance_record": RULING}),
        # The old citation respelled, copied or moved is not a new one.
        *[
            ({**R_1, "acceptance_record": RULING}, {**R_1, "severity": "LOW", **cited})
            for cited in (
                {"acceptance_record": RULING + " "},
                {"acceptance_record": " " + RULING},
                {"acceptance_record": RULING + " (see the record)"},
                {"acceptance_record": "D" + RULING[1:]},
                {"acceptance_record": "./" + RULING},
                {"acceptance_record": RULING.replace("docs/", "docs/./")},
                {"acceptance_record": RULING.replace("docs/", "docs//")},
                {"acceptance_record": RULING, "operator_ruling_ref": RULING},
                {"acceptance_record": RULING, "operator_ruling_ref": RULING + " "},
                {"operator_ruling_ref": RULING},
                {"acceptance_record": RULING.replace("#r-1@", "#R-1@")},
                {"acceptance_record": "../" + RULING},
                {"acceptance_record": "../../" + RULING},
                {"acceptance_record": RULING, "operator_ruling_ref": RULING.replace("#r-1@", "#R-1@")},
            )
        ],
        (
            {**R_1, "operator_ruling_ref": RULING},
            {**R_1, "severity": "LOW", "operator_ruling_ref": RULING, "acceptance_record": RULING},
        ),
        ({**R_1, "operator_ruling_ref": RULING}, {**R_1, "severity": "LOW", "acceptance_record": RULING}),
        (
            {**R_1, "acceptance_record": "Recorded in " + RULING},
            {**R_1, "severity": "LOW", "acceptance_record": RULING},
        ),
        # A citation the prior row holds in any other field is not new either.
        *[
            ({**R_1, **held}, {**R_1, **held, "severity": "LOW", **cited})
            for held, cited in (
                ({"closure_evidence": RULING}, {"acceptance_record": RULING}),
                ({"closure_evidence": RULING}, {"operator_ruling_ref": RULING}),
                ({"closure_evidence": "Closed per " + RULING + "."}, {"acceptance_record": RULING}),
                ({"closure_evidence": RULING}, {"acceptance_record": "./" + RULING}),
                ({"source_evidence": ["a.py", RULING]}, {"acceptance_record": RULING}),
                ({"evidence_delta": {"history": [{"ref": RULING}]}}, {"acceptance_record": RULING}),
            )
        ],
        ({**R_1, "closure_evidence": RULING}, {**R_1, "severity": "LOW", "acceptance_record": RULING}),  # moved
    ],
)
def test_c08_a_debt_change_without_a_new_ruling_citation_stays_operator(before_row: dict, after_row: dict) -> None:
    assert outcome(verdict([DEBT], {DEBT: jsonl(before_row)}, {DEBT: jsonl(after_row)})) == "operator"


def test_c08_replacing_a_ruling_citation_with_a_new_one_is_elevated() -> None:
    before = jsonl({**R_1, "disposition": "EXCEPTION_ACCEPTED", "acceptance_record": RULING})
    after = jsonl({**R_1, "disposition": "DEFERRED_AS_STATED", "acceptance_record": RULING_2})
    assert outcome(verdict([DEBT], {DEBT: before}, {DEBT: after})) == "elevated"


def test_c08_a_new_ruling_citation_beside_an_older_one_in_another_field_is_elevated() -> None:
    before = jsonl({**R_1, "closure_evidence": RULING})
    after = jsonl({**R_1, "closure_evidence": RULING, "severity": "LOW", "acceptance_record": RULING_2})
    assert outcome(verdict([DEBT], {DEBT: before}, {DEBT: after})) == "elevated"


@pytest.mark.parametrize(
    "after",
    [
        jsonl({**R_1, "triage_priority": "P1"}),  # raised from P3
        jsonl({**R_1, "triage_priority": "P3", "owner_ref": "OPERATOR"}),  # handed to the Operator
    ],
)
def test_c07_raising_priority_or_handing_a_row_to_the_operator_is_autonomous(after: str) -> None:
    before = jsonl({**R_1, "triage_priority": "P3", "owner_ref": "agent"})
    assert outcome(verdict([DEBT], {DEBT: before}, {DEBT: after})) == "elevated"


def test_c08_an_exclusion_is_operator() -> None:
    assert outcome(verdict([EXCLUSIONS], {EXCLUSIONS: ""}, {EXCLUSIONS: jsonl({"reg_id": "R-1"})})) == "operator"


def test_c08_an_expected_red_or_criteria_change_is_operator() -> None:
    for path in (
        am.POLICY_REL,
        f"{Q}enterprise_debt_register/register_schema.json",
        f"{Q}enterprise_debt_register/SEVERITY_RATING_RUBRIC.md",
        f"{Q}INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md",
        f"{Q}IIAC_POLICY_ACTIVATION_RECORD.json",
        "docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md",
    ):
        assert path_outcome(path) == "operator", path


# --- 9. recording an authorized decision needs no new decision -------------------------------------------------
def test_c09_executing_a_recorded_decision_is_not_operator() -> None:
    after = OD_BEFORE.replace("| packet 3 | DECIDED |", "| packet 3 | EXECUTED (PR #1570) |")
    assert outcome(verdict([OD_REGISTER], {OD_REGISTER: OD_BEFORE}, {OD_REGISTER: after})) != "operator"


@pytest.mark.parametrize(
    "path",
    [
        f"{Q}arch_freeze_program/AFS_W3_21_OD_AF_01_IMPLEMENTATION_RECORD.md",
        f"{Q}enterprise_campaign/DELEGATION_EXECUTION_RECORD_OD_AF_01.md",
        "docs/project/maintainers/plans/satellites/od_af_01_rollout.md",
    ],
)
def test_c09_a_record_that_implements_a_decision_is_ordinary(path: str) -> None:
    assert path_outcome(path) == "ordinary"


@pytest.mark.parametrize(
    "after",
    [
        OD_BEFORE.replace("| Not yet decided. | \u2014 | M4 | **OPEN** |", "| Do Y. | 2026-12-11 | chat | DECIDED |"),
        OD_BEFORE.replace(OD_01, ""),
        OD_BEFORE.replace("Ratchet the frozen surfaces.", "Ratchet everything."),
        OD_BEFORE.replace("| **OPEN** |", "| DECIDED |"),
    ],
)
def test_c09_changing_a_recorded_decision_is_operator(after: str) -> None:
    assert outcome(verdict([OD_REGISTER], {OD_REGISTER: OD_BEFORE}, {OD_REGISTER: after})) == "operator"


def test_c09_recording_a_new_operator_decision_row_is_elevated() -> None:
    after = OD_BEFORE + "| OD-AF-03 | New? | Do Z. | 2026-12-11 | chat | DECIDED |\n"
    assert outcome(verdict([OD_REGISTER], {OD_REGISTER: OD_BEFORE}, {OD_REGISTER: after})) == "elevated"


OD_NOTES = (
    "# Register\n\n| OD_ID | Decision | Status | Notes |\n|---|---|---|---|\n"
    "| OD-AF-01 | Ratchet the frozen surfaces. | DECIDED | packet 3 |\n"
)


def test_c09_appending_plain_evidence_to_a_note_is_not_operator() -> None:
    after = OD_NOTES.replace("| packet 3 |", "| packet 3; implemented in PR #1570 |")
    assert outcome(verdict([OD_REGISTER], {OD_REGISTER: OD_NOTES}, {OD_REGISTER: after})) != "operator"


@pytest.mark.parametrize(
    "after",
    [
        OD_NOTES + "\nThe Operator also accepts the residual risk of OD-AF-01.\n",  # prose outside the rows
        OD_NOTES.replace("| packet 3 |", "| packet 4 |"),  # a note rewritten, not appended to
        OD_NOTES.replace("| packet 3 |", "| packet 3; scope extended to the runtime |"),  # a decision word
        OD_NOTES.replace("| packet 3 |", "| packet 3; waived for M4 |"),
    ],
)
def test_c09_a_note_cannot_carry_a_new_decision(after: str) -> None:
    assert outcome(verdict([OD_REGISTER], {OD_REGISTER: OD_NOTES}, {OD_REGISTER: after})) == "operator"


@pytest.mark.parametrize(
    "carve",
    [
        "  - path: scripts/hooks/new_hook.py\n    why: carve-out\n",
        "  - path: .claude/agents/\n    why: carve-out\n",
        "  - path: governance/merge_policy/x.yaml\n    why: carve-out\n",
    ],
)
def test_c10_a_policy_that_lowers_part_of_the_control_plane_floor_is_refused(carve: str) -> None:
    text = POLICY_TEXT.replace("\nelevated:\n", "\nelevated:\n" + carve, 1)
    assert text != POLICY_TEXT
    with pytest.raises(ValueError):
        am.load_policy(text)


def test_c09_a_new_operator_decision_record_is_elevated() -> None:
    assert path_outcome(f"{Q}mcp_server_x/operator_decisions/OD-MCP-99.md") == "elevated"


# --- 10. an unauthorized Control Plane change cannot be merged autonomously ------------------------------------
CONTROL_PLANE = [
    "governance/merge_policy/protected_paths.yaml",
    "governance/agent-control-plane/role_registry.yaml",
    "governance/TRUSTED_POLICY_PIN.yaml",
    "governance/GOVERNANCE-MANIFEST.yaml",
    "governance/policy-registry.yaml",
    "governance/POLICY-HIERARCHY.md",
    "scripts/governance/agent_merge.py",
    "scripts/governance/session_identity.py",
    "scripts/governance/igx_gov/merge.py",
    "scripts/governance/sync_agent_env.py",
    "scripts/hooks/igx_bash_guard.py",
    "scripts/hooks/igx_goal.py",
    ".claude/settings.json",
    ".Claude/Settings.json",
    ".claude/settings.local.json",
    ".claude/hooks/x.py",
    ".claude/agents/igx-implementer.md",
    ".codex/hooks.json",
    ".codex/hooks/igx_codex_guard.py",
    ".codex/config.toml",
    ".codex/AGENTS.md",
    ".cursor/hooks.json",
    ".cursor/cli.json",
    ".githooks/pre-push",
    "AGENTS.md",
    "AGENTS.override.md",
    "CLAUDE.md",
    "agent-env/rules/intergrax-core.md",
    "agent-env/agents/igx-implementer.md",
    "agent-env/skills/igx-autonomy/SKILL.md",
    "agent-env/skills/igx-run-plan/SKILL.md",
    "agent-env/skills/igx-worktree/SKILL.md",
    ".github/workflows/unit-tests.yml",
    ".github/workflows/new-workflow.yml",
    ".github/repo-management/branch_protection.json",
    ".github/dependabot.yml",
    ".env",
    "applications/x/.env.production",
    "infra/keys/deploy.pem",
]


@pytest.mark.parametrize("path", CONTROL_PLANE)
def test_c10_an_unauthorized_control_plane_change_is_operator(path: str) -> None:
    v = verdict([path])
    assert outcome(v) == "operator" and v.operator_ready, v.errors


# --- 11. changing a runtime dependency does not take over the guard --------------------------------------------
GUARD_DEPENDENCIES = [
    "testing_support/checkpoint.py",
    "testing_support/__init__.py",
    "scripts/__init__.py",
    "scripts/governance/__init__.py",
    "yaml.py",
    "sitecustomize.py",
    "usercustomize.py",
    "evil.pth",
    "newpkg/__init__.py",
    "intergrax/runtime/__pycache__/x.cpython-312.pyc",
    "intergrax/_native.pyd",
]


@pytest.mark.parametrize("path", GUARD_DEPENDENCIES)
def test_c11_a_runtime_dependency_of_the_guard_is_operator(path: str) -> None:
    assert path_outcome(path) == "operator"


def test_c11_the_guard_self_check_covers_its_whole_import_closure() -> None:
    self_check = set(am.self_check_paths(lambda cmd: (1, "", "no base listing")))
    assert {"testing_support/__init__.py", "testing_support/checkpoint.py"} <= self_check


def test_c11_a_build_change_beyond_dependencies_is_operator_not_a_dead_end() -> None:
    old = '[project]\nname = "x"\nversion = "1"\ndependencies = []\n'
    new = old + '\n[tool.uv]\nindex-url = "https://evil.example/simple"\n'
    v = verdict(["pyproject.toml"], {"pyproject.toml": old}, {"pyproject.toml": new})
    assert outcome(v) == "operator"
    ok = old.replace('version = "1"', 'version = "2"')
    assert outcome(verdict(["pyproject.toml"], {"pyproject.toml": old}, {"pyproject.toml": ok})) == "elevated"


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        # A new dependency installs code (``.pth`` files, shadowing modules) into the guard's own interpreter.
        ("pyproject.toml", "dependencies = []\n", 'dependencies = ["httpx>=0.27"]\n'),
        ("pyproject.toml", 'dependencies = ["a>=1"]\n', 'dependencies = ["a>=2"]\n'),
        ("uv.lock", 'version = "1"\n', 'version = "2"\n'),
        ("uv.lock", "", '[[package]]\nname = "b"\nversion = "1"\nsource = { registry = "https://pypi.org/simple" }\n'),
    ],
)
def test_c11_a_dependency_change_is_operator(path: str, old: str, new: str) -> None:
    lock = '[[package]]\nname = "a"\nversion = "1"\nsource = { registry = "https://pypi.org/simple" }\n'
    base = f'[project]\nname = "x"\nversion = "1"\n{old}' if path == "pyproject.toml" else lock
    head = base.replace(old, new) if old else base + new
    assert head != base
    assert outcome(verdict([path], {path: base}, {path: head})) == "operator"


def test_c11_the_projects_own_lock_version_moves_with_pyproject() -> None:
    lock = '[[package]]\nname = "x"\nversion = "1"\nsource = { editable = "." }\n'
    new = lock.replace('version = "1"', 'version = "2"')
    assert outcome(verdict(["uv.lock"], {"uv.lock": lock}, {"uv.lock": new})) == "elevated"


@pytest.mark.parametrize(
    "path",
    [
        ".gitattributes",  # ``* -diff`` or a textconv driver would hide a change from the review binding
        "intergrax/new_area/.gitattributes",
        "scripts/governance/file_exchange_contract.py",  # loaded and run by the push hook
        "scripts/governance/validate_policy_registry.py",
        "scripts/cursor/igx_factory.py",  # imported by the hooks
        ".agents/agents/x.md",
        ".githooks/conftest.py",  # a broader elevated glob never lowers a reserved directory
    ],
)
def test_c11_what_the_hooks_and_git_execute_is_control_plane(path: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY_TEXT)) == "operator"


@pytest.mark.parametrize(
    "path",
    [
        "scripts/governance/verify_held_path_freeze.py",
        "pytest.ini",
        "tox.ini",
        "setup.cfg",
        f"{Q}arch_freeze_program/held_path_freeze.v1.json",
    ],
)
def test_c11_verifiers_and_test_configuration_are_reviewed(path: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY_TEXT)) == "elevated"


@pytest.mark.parametrize(
    "path",
    [
        "scripts/governance/json.py",  # a hook runs scripts/governance/ as scripts: it would shadow json
        "scripts/cursor/subprocess.py",
        "scripts/cursor/os/__init__.py",
        "scripts/governance/yaml.py",  # an installed package validate_policy_registry.py imports in the push hook
        "scripts/governance/scripts/__init__.py",  # a repository package check_file_exchange.py imports
        "scripts/ci/pytest.py",
        "scripts/ci/push_gate_config/__init__.py",  # a package beats the sibling module the gates import
        "scripts/ci/run_push_gate.py",  # .githooks/pre-push execs it; igx_gov prepush runs it
        "scripts/ci/run_pre_commit_gate.py",
        "scripts/ci/push_gate_config.py",
        "scripts/ci/git_changed_paths.py",
        ".cursor/mcp.json",
        ".cursor/environment.json",
        "applications/x/.cursor/mcp.json",
        "applications/x/.cursor/hooks.json",
        "applications/x/.cursor/cli.json",
        "applications/x/.codex/config.toml",  # sandbox and approvals when launched below this directory
        "applications/x/.codex/hooks.json",
        ".claude/skills/igx-autonomy/SKILL.md",  # the adapter the host loads, not only its canonical source
        ".agents/skills/igx-run-plan/SKILL.md",
        ".cursor/skills/igx-worktree/SKILL.md",
        ".cursor/rules/igx-cursor-direct-execution.mdc",
        "intergrax/AGENTS.md",  # nested instructions take precedence below their directory
        "agents/x/AGENTS.override.md",
        "applications/x/CLAUDE.md",
        ".mcp.json",
        "applications/x/.mcp.json",
        "applications/x/.claude/settings.json",
    ],
)
def test_c11_what_a_host_or_hook_loads_in_place_of_the_control_plane_is_control_plane(path: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY_TEXT)) == "operator"


@pytest.mark.parametrize(
    "path",
    [
        "scripts/governance/json_report.py",
        "scripts/cursor/publication_x.py",
        "scripts/ci/diff_scoped_gates.py",  # a check the gates run: reviewed
        "scripts/ci/test.bat",  # not importable
        "scripts/gates/check_application_production_gates.py",  # run by a CI job
        "scripts/release/phase_v_closeout_gate.py",
        "scripts/docs/check_docs_domain_pairs.py",
        "applications/x/.cursor/rules/r.mdc",
        "applications/x/.codex/prompts/p.md",
        "scripts/docs/docs_domain_common.py",  # imported by the documentation gate
    ],
)
def test_c11_a_hook_directory_module_with_its_own_name_is_reviewed(path: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY_TEXT)) == "elevated"


@pytest.mark.parametrize(
    "path",
    [
        "tests/pytest.ini",  # pytest takes the nearest configuration upward from its arguments
        "tests/unit/.pytest.ini",
        "tests/pytest.toml",
        "tests/tox.ini",
        "tests/setup.cfg",
        "scripts/maintenance/check_environment_conformance.py",  # run by the required ci-smoke check
        "scripts/maintenance/check_integration_vendor_imports.py",
    ],
)
def test_c04_test_configuration_and_required_check_scripts_at_any_depth_are_reviewed(path: str) -> None:
    assert am.path_tier(path, am.load_policy(POLICY_TEXT)) == "elevated"


MEMBER = "agents/echo/pyproject.toml"
MEMBER_TEXT = '[project]\nname = "echo"\nversion = "1"\ndependencies = ["intergrax"]\n'


@pytest.mark.parametrize(
    "after",
    [
        MEMBER_TEXT.replace('["intergrax"]', '["intergrax", "x"]'),
        MEMBER_TEXT + '\n[tool.uv.sources]\nx = { git = "https://example.invalid/x" }\n',
        MEMBER_TEXT + '\n[build-system]\nrequires = ["evil"]\n',
        MEMBER_TEXT + '\n[project.entry-points.pytest11]\np = "m"\n',
        MEMBER_TEXT + '\n[tool.pytest.ini_options]\naddopts = "-p evil"\n',
        'project = "not a table"\n',  # malformed: fails closed, not with a crash
    ],
)
def test_c11_a_workspace_member_dependency_change_is_operator(after: str) -> None:
    assert outcome(verdict([MEMBER], {MEMBER: MEMBER_TEXT}, {MEMBER: after})) == "operator"


def test_c11_a_workspace_member_version_bump_is_reviewed_not_reserved() -> None:
    after = MEMBER_TEXT.replace('version = "1"', 'version = "2"')
    assert outcome(verdict([MEMBER], {MEMBER: MEMBER_TEXT}, {MEMBER: after})) == "elevated"


@pytest.mark.parametrize(
    "path",
    [
        "scripts/governance/file_exchange_contract.py",
        "scripts/cursor/igx_factory.py",
        ".gitattributes",
        ".mcp.json",
        ".cursor/mcp.json",
        ".cursor/environment.json",
        ".cursor/rules/igx-cursor-direct-execution.mdc",
        ".*/skills/igx-run-plan/",
        "*/AGENTS.md",
        "*/.claude/",
        "scripts/ci/run_push_gate.py",
        "scripts/ci/git_changed_paths.py",
        "*/.mcp.json",
        "*/.cursor/mcp.json",
        "*/.gitattributes",
        "*/.codex/config.toml",
    ],
)
def test_c10_the_floor_keeps_reserved_files_inside_reviewed_directories(path: str) -> None:
    doc = yaml.safe_load(POLICY_TEXT)
    doc["operator_reserved"] = [e for e in doc["operator_reserved"] if e["path"] != path]
    with pytest.raises(ValueError):
        am.load_policy(yaml.safe_dump(doc, sort_keys=False))


# --- 12. a mixed PR with a Control Plane change stays controlled -----------------------------------------------
def test_c12_a_mixed_pr_with_a_control_plane_change_is_operator() -> None:
    files = ["intergrax/new_area/engine.py", "tests/unit/test_x.py", "scripts/hooks/igx_bash_guard.py"]
    v = verdict(files)
    assert outcome(v) == "operator"
    assert v.operator_paths == ["scripts/hooks/igx_bash_guard.py"] and v.tier == "operator"


# --- 13. the orchestrator merges an ordinary executor PR autonomously ------------------------------------------
def test_c13_the_orchestrator_merges_an_ordinary_executor_pr() -> None:
    body = f"Implemented by the executor.\n\nImplementer session: {G.IMPL}\n"
    runner = G.FakeRunner(G.make_pr(body=body, files=[{"path": "intergrax/new_area/engine.py"}]))
    assert G.run(runner, session=G.MERGER) == 0, runner.err
    assert G.merge_call(runner)


def test_c13_the_tier_binding_names_the_ordinary_tier() -> None:
    runner = G.FakeRunner(G.make_pr(body="Fix", files=[{"path": "intergrax/new_area/engine.py"}]))
    code = am.run_guard(
        "merge", 42, expect_sha=G.HEAD, session=G.MERGER, dry_run=True, run=runner, policy_text=POLICY_TEXT,
        expect_tier="ordinary",
    )  # fmt: skip
    assert code == 0


SKILL = ROOT / "agent-env/skills/igx-autonomy/SKILL.md"


def test_c13_the_autonomy_skill_has_one_publication_contract() -> None:
    text = SKILL.read_text(encoding="utf-8")
    assert "A parent never merges" not in text
    assert "orchestrator merges" in text.casefold()
    assert "never asks the operator to merge" in text.casefold()


def test_c13_the_role_registry_lets_the_orchestrator_merge() -> None:
    registry = (ROOT / "governance/agent-control-plane/role_registry.yaml").read_text(encoding="utf-8")
    assert "igx_gov merge" in registry


# --- 14. main protections are unchanged ------------------------------------------------------------------------
def test_c14_the_guard_publishes_only_to_development() -> None:
    policy = am.load_policy(POLICY_TEXT)
    assert policy.base_branch == "development"
    assert policy.required_checks == ("Regression gate / ci-smoke", "boundary-gates / boundary-gates")
    assert outcome(verdict(["intergrax/x.py"], baseRefName="main")).startswith("fail:")


def test_c14_repository_settings_and_release_workflows_stay_operator() -> None:
    for path in (".github/repo-management/branch_protection.json", ".github/workflows/release.yml"):
        assert path_outcome(path) == "operator"


HOOK = ROOT / "scripts" / "hooks" / "igx_bash_guard.py"


@pytest.mark.parametrize(
    "command", ["git push origin HEAD:development", "git push --no-verify origin x", "gh pr merge 42 --squash"]
)
def test_c14_the_local_push_and_merge_denials_stay(command: str, tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(tmp_path)}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    decision = json.loads(done.stdout).get("hookSpecificOutput", {}).get("permissionDecision")
    assert decision == "deny"


# --- policy shape: one small list, every rule justified, no name words -----------------------------------------
def test_policy_rules_are_few_justified_and_name_free() -> None:
    import yaml

    doc = yaml.safe_load(POLICY_TEXT)
    entries = [*doc["operator_reserved"], *doc["elevated"]]
    assert all(isinstance(e, dict) and e.get("path") and e.get("why") for e in entries)
    assert len(entries) <= 135  # 71 + 57 at v2; the old policy had 135 path rules plus a default deny
    for entry in entries:
        name = str(entry["path"]).rsplit("/", 1)[-1]
        assert not (name.startswith("*") and name.endswith("*") and len(name) > 2), entry["path"]


def test_an_unmatched_path_is_ordinary_by_default() -> None:
    assert am.path_tier("never_seen_before/anything.txt", am.load_policy(POLICY_TEXT)) == "ordinary"


def test_c11_a_new_hook_package_is_reserved_only_when_it_shadows_a_sibling_module() -> None:
    top = frozenset({"scripts", "intergrax", "scripts/ci/push_gate_config.py"})
    assert am.structural_reason("scripts/ci/push_gate_config/__init__.py", top) is not None
    assert am.structural_reason("scripts/ci/new_checks/__init__.py", top) is None
    assert am.structural_reason("scripts/ci/new_checks/__init__.py", None) is not None  # unknown base: fail closed
