# © Artur Czarnecki. All rights reserved.
"""Package B1: the seven entries moved from the Operator tier to the elevated tier, each behind one classifier.

Both directions per moved path: a recognized non-weakening change is elevated; a weakening, unparseable or unknown
shape stays Operator tier. Everything the plan leaves at the Operator tier is still there.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am

ROOT = Path(__file__).resolve().parents[3]
POLICY = (ROOT / am.POLICY_REL).read_text(encoding="utf-8")
Q = "docs/project/maintainers/qualification/"
AF = f"{Q}arch_freeze_program/"
RED = f"{AF}known_red_register.v1.json"
DISP = f"{Q}arch_freeze_b1_mandatory_dispositions.json"
RW = f"{AF}rw_plan.v1.json"
BIND = f"{AF}rw_plan_bindings.v1.json"
RESULT = f"{AF}continuation/RED_FIRST_V5_RESULT.json"
DEBT = f"{Q}enterprise_debt_register/exclusions.jsonl"
AUDIT = "docs/audit_results/2026-12-10/finding.md"
MOVED = [RED, DISP, RW, BIND, RESULT, f"{Q}enterprise_debt_register/new.jsonl", AUDIT]

STAYS_OPERATOR = [
    f"{Q}IIAC_POLICY_ACTIVATION_RECORD.json",
    f"{Q}iiac_evidence/x.json",
    f"{Q}INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md",
    f"{Q}schemas/x.json",
    f"{Q}examples/x.json",
    f"{Q}ARCH_FREEZE_SHA_LADDER.md",
    f"{Q}ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md",
    f"{Q}PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md",
    f"{Q}ent_audit_x/od_ent_02_compensating.v1.json",
    f"{AF}held_path_freeze.v1.json",
    f"{AF}SOURCES.sha256",
    f"{AF}mep-af2_v2.1.md",
    f"{AF}operator_x.md",
    f"{AF}manifests/layer_manifest.draft.json",
    f"{AF}continuation/RED_FIRST_V5_RED_CLASSES_PACKET.md",
    "docs/project/technical/devos/README.md",
    "docs/project/technical/guides/AGENT_INSTRUCTIONS.md",
    "docs/project/maintainers/bootstrap/x.txt",
    "governance/POLICY-HIERARCHY.md",
    "scripts/anything.py",
    "governance/merge_policy/protected_paths.yaml",
    "tests/integration/conftest.py",
]


# Snapshot of governance/merge_policy/protected_paths.yaml on development (before package B).
DEV_NEVER = (
    "intergrax/runtime/policy/",
    "intergrax/runtime/governance/",
    "intergrax/core/security/",
    "intergrax/runtime/security/",
    "intergrax/runtime/sandbox/",
    "intergrax/runtime/execution/authority/",
    "[!d]*secret*",
    "[!d]*credential*",
    "[!d]*identity_provider*",
    "[!d]*permission*",
    "[!d]*/auth/*",
    "[!d]*/auth.py",
    "[!d]*_auth.py",
    "[!d]*_auth_*",
    "[!d]*/deploy/*",
    "[!d]*.env",
    "[!d]*.env[!.]*",
    "[!d]*.env.",
    "[!d]*.env.[!e]*",
    "[!d]*.env.e",
    "[!d]*.env.e[!x]*",
    "[!d]*.env.ex",
    "[!d]*.env.ex[!a]*",
    "[!d]*.env.exa",
    "[!d]*.env.exa[!m]*",
    "[!d]*.env.exam",
    "[!d]*.env.exam[!p]*",
    "[!d]*.env.examp",
    "[!d]*.env.examp[!l]*",
    "[!d]*.env.exampl",
    "[!d]*.env.exampl[!e]*",
    "[!d]*.env.example?*",
    "[!d]*dockerfile*",
    "[!d]*docker-compose*",
    "tests/unit/governance/",
    "conftest.py",
    "tests/conftest.py",
    "tests/acceptance/conftest.py",
    "tests/conformance/conftest.py",
    "tests/contract/conftest.py",
    "tests/e2e/conftest.py",
    "tests/integration/conftest.py",
    "tests/qualification/conftest.py",
    "tests/system/conftest.py",
    "tests/unit/conftest.py",
    "tests/*qualification*conftest.py",
    "tests/unit/governance/*conftest.py",
    "scripts/*conftest.py",
    "testing_support/pytest_temp_plugin.py",
    "testing_support/pytest_temp_root.py",
    "docs/*delegation*",
    "docs/*decision_register*",
    "docs/*/operator_decisions/*",
    "docs/*authorization_record*",
    "docs/project/technical/devos/",
    "docs/project/technical/guides/agent_*.md",
    "docs/project/technical/guides/cursor_token_setup.md",
    "docs/project/technical/guides/enterprise_quality_workflow.md",
    "docs/project/maintainers/bootstrap/",
    "governance/POLICY-HIERARCHY.md",
    "docs/project/maintainers/qualification/iiac_*",
    "docs/project/maintainers/qualification/integrax_internal_independent_agent_certification_*",
    "docs/project/maintainers/qualification/schemas/",
    "docs/project/maintainers/qualification/examples/",
    "docs/project/maintainers/qualification/arch_freeze_sha_ladder.md",
    "docs/project/maintainers/qualification/arch_freeze_frz_acceptance_matrix.md",
    "docs/project/maintainers/qualification/arch_freeze_b1_mandatory_dispositions.json",
    "docs/project/maintainers/qualification/pdc_to_arch_freeze_residual_qualification.md",
    "docs/project/maintainers/qualification/enterprise_debt_register/",
    "docs/project/maintainers/qualification/ent_audit_x/od_ent_02_*",
    "docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json",
    "docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json",
    "docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json",
    "docs/project/maintainers/qualification/arch_freeze_program/known_red_register.v1.json",
    "docs/project/maintainers/qualification/arch_freeze_program/sources.sha256",
    "docs/project/maintainers/qualification/arch_freeze_program/mep-af2_v2.1.md",
    "docs/project/maintainers/qualification/arch_freeze_program/operator_*",
    "docs/project/maintainers/qualification/arch_freeze_program/manifests/",
    "docs/project/maintainers/qualification/arch_freeze_program/continuation/red_first_*_result.json",
    "docs/project/maintainers/qualification/arch_freeze_program/continuation/red_first_v5_red_classes_packet.md",
    "docs/audit_results/",
)
DEV_PROTECTED = (
    ".claude/settings*.json",
    ".claude/hooks/",
    ".cursor/hooks*",
    "scripts/hooks/",
    "agent-env/rules/",
    "agent-env/agents/",
    "agent-env/skills/igx-autonomy/",
    "agent-env/skills/igx-run-plan/",
    "governance/agent-control-plane/",
    "governance/TRUSTED_POLICY_PIN.yaml",
    "governance/merge_policy/",
    "tests/unit/governance/test_claude_surface_unchanged.py",
    "tests/unit/governance/fixtures/team_settings_base.json",
    "tests/unit/governance/test_agent_merge_guard.py",
    ".github/",
    "scripts/governance/agent_merge.py",
    "scripts/governance/igx_gov/",
    "scripts/governance/sync_agent_env.py",
)
DEV_MERGEABLE = (
    "intergrax/",
    "agents/",
    "applications/",
    "platform_proofs/",
    "tests/",
    "docs/",
    "coordination/*/SPEC.md",
    "coordination/*/REPORT.md",
)
DEV_ELEVATED = (
    "scripts/qualification/",
    "tests/unit/governance/",
    ".github/workflows/boundary-gates.yml",
    ".github/workflows/rag-guard.yml",
    ".github/workflows/llm-adapters-guard.yml",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "intergrax/*security*",
    "intergrax/*authority*",
    "intergrax/*authoriz*",
    "intergrax/*sandbox*",
    "agents/*security*",
    "agents/*authority*",
    "agents/*authoriz*",
    "agents/*sandbox*",
    "applications/*security*",
    "applications/*authority*",
    "applications/*authoriz*",
    "applications/*sandbox*",
    "platform_proofs/*security*",
    "platform_proofs/*authority*",
    "platform_proofs/*authoriz*",
    "platform_proofs/*sandbox*",
    "tests/*security*",
    "tests/*authority*",
    "tests/*authoriz*",
    "tests/*sandbox*",
)


def policy() -> am.Policy:
    return am.load_policy(POLICY)


@pytest.mark.parametrize("path", MOVED)
def test_moved_paths_are_elevated_not_operator(path: str) -> None:
    assert am.path_tier(path, policy()) == "elevated"
    assert not am.is_agent_mergeable(path, policy())


@pytest.mark.parametrize("path", STAYS_OPERATOR)
def test_everything_else_named_in_the_plan_stays_operator(path: str) -> None:
    assert am.path_tier(path, policy()) == "operator"


MOVED_ENTRIES = {
    f"{Q}arch_freeze_b1_mandatory_dispositions.json",
    f"{Q}enterprise_debt_register/",
    f"{AF}rw_plan.v1.json",
    f"{AF}rw_plan_bindings.v1.json",
    f"{AF}known_red_register.v1.json",
    f"{AF}continuation/red_first_*_result.json",
    "docs/audit_results/",
}


def test_deny_list_is_unchanged_apart_from_the_moved_entries() -> None:
    """Compared with a literal snapshot of the development policy: dropping any other entry fails here."""
    head = policy()
    dropped = MOVED_ENTRIES | set(FIXTURE_ENTRIES)
    assert dropped <= set(DEV_NEVER) and not dropped & set(head.never)
    assert [e for e in DEV_NEVER if e not in dropped] == list(head.never)
    assert "tests/unit/governance/" in head.never
    assert list(DEV_PROTECTED) == list(head.protected)
    assert list(DEV_MERGEABLE) == list(head.mergeable)
    assert set(head.elevated[:7]) == MOVED_ENTRIES
    assert list(head.elevated[7:]) == [*DEV_ELEVATED[:2], TICKETS_ENTRY, *FIXTURE_ENTRIES, *DEV_ELEVATED[2:]]


# The autonomy policy change: three global fixture files and the historical tickets move from Operator tier (never /
# default deny) to elevated; each has a deterministic classifier in agent_merge.CLASSIFIED_ENTRIES.
FIXTURE_ENTRIES = ("conftest.py", "tests/conftest.py", "tests/unit/conftest.py")
TICKETS_ENTRY = "governance/tickets/"


@pytest.mark.parametrize("path", [*FIXTURE_ENTRIES, "governance/tickets/T-X-1.md", "governance/tickets/plans/P.md"])
def test_fixture_files_and_tickets_are_elevated(path: str) -> None:
    assert am.path_tier(path, policy()) == "elevated"


@pytest.mark.parametrize(
    "path",
    [
        "tests/integration/conftest.py",
        "tests/qualification/conftest.py",
        "tests/unit/governance/conftest.py",
        "tests/unit/qualification_x/conftest.py",
        "scripts/x_conftest.py",
        "testing_support/pytest_temp_root.py",
        "testing_support/pytest_temp_plugin.py",
        "governance/merge_policy/protected_paths.yaml",
        "governance/agent-control-plane/role_registry.yaml",
        "governance/TRUSTED_POLICY_PIN.yaml",
    ],
)
def test_other_fixture_and_governance_files_stay_operator(path: str) -> None:
    assert am.path_tier(path, policy()) == "operator"


def test_every_new_elevated_entry_has_a_classifier() -> None:
    for entry in (*FIXTURE_ENTRIES, TICKETS_ENTRY):
        assert am.classifier_kind(entry) in {"conftest", "ticket"}
    assert am.classifier_kind("governance/tickets/plans/P.md") == "none"


def test_old_key_name_is_read_and_both_names_are_refused() -> None:
    old = am.load_policy(POLICY.replace("elevated:\n", "mandate_mergeable:\n", 1))
    assert old.elevated == policy().elevated
    with pytest.raises(ValueError, match="both"):
        am.load_policy(POLICY + "mandate_mergeable:\n  - README.md\n")


@pytest.mark.parametrize("entry", [f"{Q}schemas/", f"{Q}iiac_x.json", "docs/audit_results/x/", f"{Q}other.json"])
def test_an_elevated_entry_without_a_classifier_makes_the_policy_invalid(entry: str) -> None:
    with pytest.raises(ValueError, match="no change classifier"):
        am.load_policy(POLICY.replace("elevated:\n", f"elevated:\n  - {entry}\n", 1))


# --- classifiers -------------------------------------------------------------------------------------------------


def register(rows: list[dict] | None = None, **top: object) -> str:
    base = {
        "schema": "af2.known_red_register.v1",
        "status_values": {
            "FIXED": "disposition stays FIX; green at the SHA",
            "PROVEN-ENV": "disposition stays ENV; env_proof is PROVEN_HERE with a cited proving run",
            "NARROWED": "disposition unchanged; fewer nodes",
        },
        "rows": rows
        if rows is not None
        else [
            {
                "id": "KR-01",
                "disposition": "ENV",
                "env_proof": "PROVEN_HERE",
                "nodes": ["a::1", "a::2"],
                "evidence": "e",
            },
            {"id": "KR-02", "disposition": "FIX", "status": "NARROWED", "evidence_delta": "run 1", "nodes": ["b::1"]},
        ],
    }
    return json.dumps({**base, **top})


def edit_row(text: str, rid: str, **change: object) -> str:
    data = json.loads(text)
    for row in data["rows"]:
        if row["id"] == rid:
            for key, value in change.items():
                if value is None:
                    row.pop(key, None)
                else:
                    row[key] = value
    return json.dumps(data)


def verdict(kind: str, old: str | None, new: str | None) -> str | None:
    return am.classify_change(kind, old, new)


def test_register_recognizes_a_correction_and_a_tightening() -> None:
    old = register()
    assert verdict("register", old, old) is None
    assert verdict("register", old, edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="run @ abc")) is None
    assert verdict("register", old, edit_row(old, "KR-02", status="FIXED")) is None  # NARROWED -> FIXED on a FIX row
    assert verdict("register", old, edit_row(old, "KR-01", nodes=["a::1"])) is None  # one failing node fewer
    assert verdict("register", old, edit_row(old, "KR-01", note="clarified")) is None


@pytest.mark.parametrize("proof", ["PENDING", "QUOTED", "n/a", "", None, "proven_here", "UNKNOWN_X"])
def test_proven_env_needs_the_registers_own_env_proof(proof: str | None) -> None:
    old = edit_row(register(), "KR-01", env_proof=proof)
    new = edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="run @ abc")
    assert verdict("register", old, new) is not None
    assert "env_proof" in (verdict("register", old, new) or "")


def test_proven_env_follows_the_requirement_written_in_the_register() -> None:
    values = {"PROVEN-ENV": "disposition stays ENV; env_proof is CITED_RUN", "FIXED": "disposition stays FIX; g"}
    old = edit_row(register(status_values=values), "KR-01", env_proof="PROVEN_HERE")
    new = edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="x")
    assert verdict("register", old, new) is not None
    old = edit_row(old, "KR-01", env_proof="CITED_RUN")
    assert verdict("register", old, edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="x")) is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: edit_row(t, "KR-02", status=None),  # status removed = lowered
        lambda t: edit_row(t, "KR-02", status="OPEN"),  # unknown value
        lambda t: edit_row(t, "KR-01", status="PROVEN-ENV"),  # a status without evidence_delta
        lambda t: edit_row(t, "KR-01", nodes=["a::1", "a::2", "a::3"]),  # an added failing node = a new exemption
        lambda t: edit_row(t, "KR-01", disposition="OUT"),  # a changed disposition
        lambda t: edit_row(t, "KR-01", expires="2099-01-01"),  # a new or extended expiry
        lambda t: edit_row(t, "KR-01", evidence_delta=None, status="PROVEN-ENV"),
        lambda t: edit_row(t, "KR-01", status="FIXED", evidence_delta="x"),  # FIXED on an ENV row
        lambda t: edit_row(t, "KR-02", status="PROVEN-ENV"),  # PROVEN-ENV on a FIX row
        lambda t: edit_row(t, "KR-02", disposition="ENV"),  # a changed disposition
        lambda t: edit_row(t, "KR-02", disposition="ENV", status="PROVEN-ENV"),  # disposition moved to fit a status
        lambda t: json.dumps({**json.loads(t), "rows": json.loads(t)["rows"][:1]}),  # a removed disposition row
        lambda t: json.dumps(
            {**json.loads(t), "rows": [*json.loads(t)["rows"], {"id": "KR-03", "disposition": "ENV"}]}
        ),
        lambda t: json.dumps({**json.loads(t), "status_values": {"FIXED": "x"}}),  # a changed top-level value
        lambda t: json.dumps({**json.loads(t), "exemptions": 1}),  # a new top-level key that names an exemption
        lambda t: "{not json",
        lambda t: "[]",
    ],
)
def test_register_weakening_or_unknown_shapes_are_not_recognized(mutate) -> None:  # noqa: ANN001
    old = register()
    assert verdict("register", old, mutate(old)) is not None


def test_register_status_cannot_be_lowered() -> None:
    old = edit_row(register(), "KR-02", status="FIXED")
    assert verdict("register", old, edit_row(old, "KR-02", status="NARROWED")) == "row KR-02: status lowered"


def test_register_unparseable_old_side_is_not_recognized() -> None:
    assert verdict("register", "{broken", register()) is not None


def test_drift_recognizes_only_moved_line_numbers() -> None:
    old = json.dumps({"unknown:dynamic:a/b.py:38": "LIMIT", "unknown:dynamic:c/d.py:62": "LIMIT"})
    assert (
        verdict("drift", old, json.dumps({"unknown:dynamic:a/b.py:41": "LIMIT", "unknown:dynamic:c/d.py:62": "LIMIT"}))
        is None
    )
    for new in (
        json.dumps({"unknown:dynamic:a/b.py:38": "LIMIT"}),  # a disposition removed
        json.dumps({"unknown:dynamic:a/b.py:38": "LIMIT", "unknown:dynamic:c/d.py:62": "LIMIT", "x:1": "LIMIT"}),
        json.dumps({"unknown:dynamic:a/b.py:38": "OTHER", "unknown:dynamic:c/d.py:62": "LIMIT"}),
        json.dumps({"unknown:dynamic:a/e.py:38": "LIMIT", "unknown:dynamic:c/d.py:62": "LIMIT"}),  # another file
        json.dumps({"unknown:dynamic:a/b.py": "LIMIT", "unknown:dynamic:c/d.py:62": "LIMIT"}),  # no line number
        json.dumps({"unknown:dynamic:a/b.py:38": 1, "unknown:dynamic:c/d.py:62": "LIMIT"}),
        "nope",
    ):
        assert verdict("drift", old, new) is not None


def test_refresh_recognizes_only_pin_and_timestamp_values() -> None:
    old = json.dumps({"generated_at": "t1", "read_pin": "a", "tickets": [{"id": "T1", "lane": 2}], "lane_cap": 5})
    assert (
        verdict(
            "refresh",
            old,
            json.dumps({"generated_at": "t2", "read_pin": "b", "tickets": [{"id": "T1", "lane": 2}], "lane_cap": 5}),
        )
        is None
    )
    for new in (
        json.dumps({"generated_at": "t1", "read_pin": "a", "tickets": [{"id": "T1", "lane": 3}], "lane_cap": 5}),
        json.dumps({"generated_at": "t1", "read_pin": "a", "tickets": [], "lane_cap": 5}),
        json.dumps(
            {"generated_at": "t1", "read_pin": "a", "tickets": [{"id": "T1", "lane": 2}], "lane_cap": 5, "waiver": 1}
        ),
        json.dumps({"generated_at": ["t1"], "read_pin": "a", "tickets": [{"id": "T1", "lane": 2}], "lane_cap": 5}),
        "[1]",
        "",
    ):
        assert verdict("refresh", old, new) is not None


def test_result_is_a_new_valid_file_or_a_provenance_refresh() -> None:
    old = json.dumps(
        {"schema": "s", "integration_head": "a", "generated_at": "t", "results": [{"id": 1, "pass": True}]}
    )
    assert verdict("result", None, old) is None
    assert verdict("result", None, json.dumps({"no": "schema"})) is not None
    assert verdict("result", None, "{") is not None
    assert verdict("result", old, old.replace('"a"', '"b"')) is None
    assert verdict("result", old, old.replace("true", "false")) is not None
    assert verdict("result", old, None) is not None


def test_directory_entries_recognize_only_a_new_file() -> None:
    assert verdict("new_file", None, "text") is None
    assert verdict("new_file", None, "") is None
    assert verdict("new_file", "old", "new") is not None
    assert verdict("new_file", "old", None) is not None
    assert verdict("new_file", None, None) is not None


@pytest.mark.parametrize("kind", ["register", "drift", "refresh"])
def test_file_entries_do_not_accept_an_added_or_deleted_file(kind: str) -> None:
    assert verdict(kind, None, "{}") is not None
    assert verdict(kind, "{}", None) is not None


def test_unknown_kind_is_not_recognized() -> None:
    assert verdict("mystery", "{}", "{}") == "no classifier"


# --- tier decision on a PR ---------------------------------------------------------------------------------------


def load_guard_module():  # noqa: ANN201
    spec = importlib.util.spec_from_file_location(
        "agm_guard_fixture", Path(__file__).with_name("test_agent_merge_guard.py")
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


G = load_guard_module()


class TreeRunner(G.FakeRunner):
    """FakeRunner whose merge-base revision is ``base`` and whose trees list exactly the given files."""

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


def decide(path: str, before: str | None, after: str | None) -> am.Verdict:
    pr = G.elevated_pr(files=[{"path": path}])
    runner = TreeRunner(pr, {path: before} if before is not None else {}, {path: after} if after is not None else {})
    return am.evaluate(runner, policy(), pr, expect_sha=G.HEAD, session=G.MERGER)


def test_a_recognized_change_is_elevated_and_binds_the_tier() -> None:
    old = register()
    v = decide(RED, old, edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="green"))
    assert v.operator_paths == [] and v.tier == "elevated" and v.kind == "elevated"


def test_a_weakening_change_is_operator_with_the_reason() -> None:
    old = register()
    v = decide(RED, old, edit_row(old, "KR-01", nodes=["a::1", "a::2", "a::9"]))
    assert v.operator_paths == [RED] and v.code == am.EXIT_HUMAN and v.tier == "operator"
    assert "not recognized as non-weakening" in v.operator_error and "failing node was added" in v.operator_error


def test_a_deleted_or_unreadable_file_is_operator() -> None:
    assert decide(RED, register(), None).operator_paths == [RED]
    assert decide(RED, register(), "{broken").operator_paths == [RED]


def test_a_new_file_under_a_directory_entry_is_elevated_a_modified_one_is_operator() -> None:
    assert decide(DEBT, None, "{}").operator_paths == []
    assert decide(AUDIT, None, "# new").tier == "elevated"
    assert decide(DEBT, "{}", "{} ").operator_paths == [DEBT]
    assert decide(AUDIT, "# a", None).operator_paths == [AUDIT]


def test_a_failed_tree_read_never_looks_like_a_new_file() -> None:
    class Broken(TreeRunner):
        def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
            if list(cmd)[:2] == ["git", "ls-tree"] and "--" in list(cmd) and list(cmd)[3] == "base":
                return 128, "", "boom"
            return super().__call__(cmd)

    pr = G.elevated_pr(files=[{"path": AUDIT}])
    v = am.evaluate(Broken(pr, {}, {AUDIT: "x"}), policy(), pr, expect_sha=G.HEAD, session=G.MERGER)
    assert v.operator_paths == [AUDIT]


def test_a_moved_path_beside_an_operator_path_keeps_the_operator_decision() -> None:
    pr = G.elevated_pr(files=[{"path": RED}, {"path": "scripts/x.py"}])
    old = register()
    runner = TreeRunner(pr, {RED: old}, {RED: old})
    v = am.evaluate(runner, policy(), pr, expect_sha=G.HEAD, session=G.MERGER)
    assert v.operator_paths == ["scripts/x.py"] and v.tier == "operator"


def test_expect_tier_binds_the_merge(capsys: pytest.CaptureFixture[str]) -> None:
    pr = G.make_pr(body="Fix")
    runner = G.FakeRunner(pr)
    code = am.run_guard(
        "merge",
        42,
        expect_sha=G.HEAD,
        session=G.MERGER,
        dry_run=True,
        run=runner,
        policy_text=POLICY,
        expect_tier="elevated",
    )
    assert code == am.EXIT_FAIL and "bound to tier 'elevated'" in capsys.readouterr().err
    runner = G.FakeRunner(pr)
    assert (
        am.run_guard(
            "merge",
            42,
            expect_sha=G.HEAD,
            session=G.MERGER,
            dry_run=True,
            run=runner,
            policy_text=POLICY,
            expect_tier="product",
        )
        == am.EXIT_OK
    )
    assert "tier product" in capsys.readouterr().out


def test_register_terminal_statuses_do_not_swap() -> None:
    fixed = edit_row(register(), "KR-02", status="FIXED")
    assert verdict("register", fixed, edit_row(fixed, "KR-02", status="PROVEN-ENV", evidence_delta="x")) is not None
    proven = edit_row(edit_row(register(), "KR-01", status="PROVEN-ENV"), "KR-01", evidence_delta="x")
    assert verdict("register", proven, edit_row(proven, "KR-01", status="FIXED")) is not None
    assert verdict("register", fixed, edit_row(fixed, "KR-02", evidence_delta="newer run")) is None  # same status kept


def test_register_pairing_comes_from_the_registers_own_status_values() -> None:
    old = register()
    flipped = json.loads(old)
    flipped["status_values"]["FIXED"] = "disposition stays ENV; reversed on purpose"
    old_text, new_text = json.dumps(flipped), edit_row(json.dumps(flipped), "KR-01", status="FIXED", evidence_delta="x")
    assert verdict("register", old_text, new_text) is None  # the pairing follows the register
    broken = {**json.loads(old), "status_values": {"FIXED": 3, "NARROWED": "n", "PROVEN-ENV": "p"}}
    assert verdict("register", json.dumps(broken), edit_row(json.dumps(broken), "KR-02", status="FIXED")) is not None
