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
OD_02 = "| OD-AF-02 | Activation line? | Not yet decided. | — | M4 | **OPEN** |\n"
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
    closed = {**R_1, "disposition": "CLOSED_VERIFIED", "lifecycle_state": "CLOSED"}
    assert outcome(verdict([DEBT], {DEBT: DEBT_BEFORE}, {DEBT: jsonl(closed)})) == "elevated"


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
    ],
)
def test_c08_accepting_lowering_or_removing_a_debt_row_is_operator(after: str) -> None:
    assert outcome(verdict([DEBT], {DEBT: DEBT_BEFORE}, {DEBT: after})) == "operator"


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
        OD_BEFORE.replace("| Not yet decided. | — | M4 | **OPEN** |", "| Do Y. | 2026-12-11 | chat | DECIDED |"),
        OD_BEFORE + "| OD-AF-03 | New? | Do Z. | 2026-12-11 | chat | DECIDED |\n",
        OD_BEFORE.replace(OD_01, ""),
        OD_BEFORE.replace("Ratchet the frozen surfaces.", "Ratchet everything."),
        OD_BEFORE.replace("| **OPEN** |", "| DECIDED |"),
    ],
)
def test_c09_creating_or_changing_a_decision_is_operator(after: str) -> None:
    assert outcome(verdict([OD_REGISTER], {OD_REGISTER: OD_BEFORE}, {OD_REGISTER: after})) == "operator"


def test_c09_a_new_operator_decision_instrument_is_operator() -> None:
    assert path_outcome(f"{Q}mcp_server_x/operator_decisions/OD-MCP-99.md") == "operator"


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
    ok = old.replace("dependencies = []", 'dependencies = ["httpx>=0.27"]')
    assert outcome(verdict(["pyproject.toml"], {"pyproject.toml": old}, {"pyproject.toml": ok})) == "elevated"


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
    assert len(entries) <= 85
    for entry in entries:
        name = str(entry["path"]).rsplit("/", 1)[-1]
        assert not (name.startswith("*") and name.endswith("*") and len(name) > 2), entry["path"]


def test_an_unmatched_path_is_ordinary_by_default() -> None:
    assert am.path_tier("never_seen_before/anything.txt", am.load_policy(POLICY_TEXT)) == "ordinary"
