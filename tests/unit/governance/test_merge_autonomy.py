# © Artur Czarnecki. All rights reserved.
"""Guarded-merge autonomy: safe register extensions, the global-fixture check, the historical-ticket check and the
read-only ``tier`` report.

Real file lists (and reduced faithful copies of the real changes) of four open pull requests are replayed: a register
change with new fields, two historical-ticket edits and a root fixture addition. Every fail-closed rule has a negative
case. The cases use neutral names; nothing depends on a roadmap, campaign or task id.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am

ROOT = Path(__file__).resolve().parents[3]
POLICY = (ROOT / am.POLICY_REL).read_text(encoding="utf-8")
REGISTER = "docs/project/maintainers/qualification/arch_freeze_program/known_red_register.v1.json"
CONFTESTS = ("conftest.py", "tests/conftest.py", "tests/unit/conftest.py")
TICKETS = "governance/tickets/"


def with_tiers(text: str = POLICY) -> am.Policy:
    """The policy with the historical tickets and the three global fixture files in the elevated tier (it already is
    so when the policy on development has that change): the code is checked under both shapes."""
    have = am.load_policy(text)
    drop = [e for e in CONFTESTS if e in have.never]
    for entry in drop:
        text = text.replace(f"\n  - {entry}\n", "\n", 1)
    add = [e for e in (TICKETS, *CONFTESTS) if e not in have.elevated]
    return am.load_policy(text.replace("elevated:\n", "elevated:\n" + "".join(f"  - {e}\n" for e in add), 1))


# --- the register of a real change: new top-level keys, new per-row fields -------------------------------------------


def row(rid: str, **extra: object) -> dict:
    return {"id": rid, "disposition": "ENV", "nodes": ["a::1"], "note": "", "nodes_kind": "node_ids", **extra}


def register_pair() -> tuple[str, str]:
    values = {
        "FIXED": "disposition stays FIX; nodes run green",
        "PROVEN-ENV": "disposition stays ENV; env_proof is PROVEN_HERE with a cited proving run",
        "NARROWED": "disposition unchanged; fewer failing nodes",
    }
    old = {
        "schema": "known_red_register.v1",
        "rows": [
            row("KR-01", env_proof="PROVEN_HERE", status="PROVEN-ENV", evidence_delta="run @ 75128ba94; 321 passed."),
            row("KR-05", evidence_delta="Red not reproduced. No status change."),
            {"id": "KR-06", "disposition": "ENV", "evidence_delta": "Needs a docker daemon. No status change."},
            {"id": "KR-23", "disposition": "FIX", "nodes": ["t::1", "t::2"], "negative_test_id": "NT-KR-23-01"},
        ],
        "status_values": values,
        "status_field": "Optional per-row `status`; `disposition` is never changed by status.",
    }
    new = json.loads(json.dumps(old))
    new["rows"][0].update(red_class="PROVEN-ENV", class_basis="env_proof PROVEN_HERE; proving run in evidence_delta")
    new["rows"][1].update(red_class="PENDING-ENV", pending_reason="Needs a secret on the runner.", afs_task="AFS-W3-22")
    new["rows"][2].update(
        red_class="PENDING-ENV",
        out_proposal="PROPOSAL only: OUT if the Operator records a decision; not applied.",
        evidence_delta="Needs a docker daemon. No status change. Owner of proving: AFS-W3-22.",
    )
    new["rows"][3].update(
        red_class="NARROWED", status="NARROWED", evidence_delta="re-run: 1 failed", registered_red_count=11
    )
    new["red_classes"] = {"FIXED": "nodes run green", "OUT": "excluded by a cited Operator decision"}
    new["afs_fix_task"] = "AFS-W3-22"
    new["afs_classification"] = {"item": "AFS-W2-05", "unclassified": 0, "counts": {"FIXED": 12, "PROVEN-ENV": 4}}
    return json.dumps(old), json.dumps(new)


def verdict(kind: str, old: str | None, new: str | None) -> str | None:
    return am.classify_change(kind, old, new)


def test_register_change_with_added_keys_and_fields_is_recognized() -> None:
    old, new = register_pair()
    assert verdict("register", old, new) is None


def edited(text: str, fn) -> str:  # noqa: ANN001
    data = json.loads(text)
    fn(data)
    return json.dumps(data)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("status_field"),  # a removed top-level key
        lambda d: d["rows"].pop(1),  # a removed row
        lambda d: d["rows"][0].pop("note"),  # a removed row field
        lambda d: d["rows"][0].pop("status"),  # a removed status = lowered
        lambda d: d["rows"][3].update(status="NARROWED", disposition="ENV"),  # a changed decision field
        lambda d: d["rows"][0].update(env_proof="PENDING"),  # a changed existing field
        lambda d: d["rows"][3].update(status="FIXED"),  # a terminal status that does not follow the register
        lambda d: d.update(status_values={"FIXED": "x"}),  # a changed top-level value
        lambda d: d.update(waivers=[]),  # an added key that names an exemption
        lambda d: d.update(red_classes={"A": {"operator_decision": "x"}}),  # a decision key inside an added value
        lambda d: d["rows"][1].update(operator_decision="OD-1"),  # an Operator decision field
        lambda d: d["rows"][1].update(expires="2099-01-01"),  # an expiry
        lambda d: d["rows"][1].update(red_class="OUT"),  # OUT is the Operator's
        lambda d: d["rows"][1].update(red_class="FIXED"),  # a class that claims more than the status
        lambda d: d["rows"][1].update(disposition="OUT"),  # a changed disposition
        lambda d: d["rows"].append({"id": "KR-99", "disposition": "ENV"}),  # a new registered red that may stay red
        lambda d: d["rows"].append({"id": "KR-99", "disposition": "FIX", "status": "FIXED"}),  # a new row with status
        lambda d: d["rows"].append({"id": "KR-99", "disposition": "FIX", "skip_nodes": ["x"]}),
        lambda d: d["rows"].append({"id": "KR-23", "disposition": "FIX"}),  # a duplicate id
        lambda d: d["rows"][0].update(nodes=["a::1", "a::9"]),  # an added failing node
    ],
)
def test_register_extension_keeps_every_fail_closed_rule(mutate) -> None:  # noqa: ANN001
    old, new = register_pair()
    assert verdict("register", old, edited(new, mutate)) is not None


def test_register_may_gain_a_new_fix_row() -> None:
    old, new = register_pair()
    added = edited(new, lambda d: d["rows"].append({"id": "KR-99", "disposition": "FIX", "note": "n", "x_info": 1}))
    assert verdict("register", old, added) is None


@pytest.mark.parametrize("bad", ["{not json", "[]", "", "null"])
def test_register_unparseable_or_wrong_shape_is_refused(bad: str) -> None:
    old, new = register_pair()
    assert verdict("register", old, bad) is not None
    assert verdict("register", bad, new) is not None


def test_refresh_and_result_accept_a_safe_added_key_only() -> None:
    old = json.dumps({"generated_at": "t1", "tickets": [{"id": "T1"}]})
    assert verdict("refresh", old, json.dumps({"generated_at": "t2", "tickets": [{"id": "T1"}], "note": "n"})) is None
    for new in (
        json.dumps({"tickets": [{"id": "T1"}]}),  # a removed key
        json.dumps({"generated_at": "t1", "tickets": [{"id": "T1"}], "exempt": ["x"]}),
        json.dumps({"generated_at": "t1", "tickets": [{"id": "T1"}], "expires_at": "2099"}),
    ):
        assert verdict("refresh", old, new) is not None


# --- global pytest fixtures ------------------------------------------------------------------------------------------

CONF_OLD = '''# header
"""Repository-wide pytest fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from testing_support.pytest_admission import apply_pytest_admission
from testing_support.pytest_temp_root import apply_invocation_pytest_basetemp

_REPO_ROOT = Path(__file__).resolve().parent
GATE_HARNESS_API_KEY = "gate-test-harness-key"


def pytest_configure(config: pytest.Config) -> None:
    """Admit the run and assign an invocation-owned basetemp."""
    apply_pytest_admission(config)
    apply_invocation_pytest_basetemp(config, _REPO_ROOT)


@pytest.fixture
def harness_auth_headers() -> dict[str, str]:
    """Headers for product hosts."""
    return {"X-Api-Key": os.environ.get("INTERGRAX_HARNESS_API_KEY", GATE_HARNESS_API_KEY)}


@pytest.fixture
def product_harness_api_key(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", GATE_HARNESS_API_KEY)
    return GATE_HARNESS_API_KEY
'''
# The real change: one import and one autouse fixture that sets a generated environment value.
CONF_REAL_NEW = (
    CONF_OLD.replace("import os\n", "import os\nimport secrets\n")
    + '''

@pytest.fixture(autouse=True)
def _strict_host_signing_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """Product host factories refuse a missing signing secret; give tests a generated one."""
    monkeypatch.setenv("INTERGRAX_CRITICAL_ACTION_SIGNING_KEY", "tv-" + secrets.token_urlsafe(32))
'''
)


def conf(old: str = CONF_OLD, new: str | None = None) -> str | None:
    return verdict("conftest", old, new if new is not None else CONF_REAL_NEW)


def test_conftest_real_change_is_recognized() -> None:
    assert conf() is None
    assert conf(CONF_OLD, CONF_OLD) is None
    assert conf(CONF_OLD, CONF_OLD.replace("Headers for product hosts.", "Headers for hosts.")) is None  # docstring


def test_conftest_smoke_list_may_only_grow() -> None:
    old = 'CI_SMOKE_FILES: frozenset[str] = frozenset({"a.py", "b.py"})\n'
    assert conf(old, old.replace('"b.py"', '"b.py", "c.py"')) is None
    assert conf(old, old.replace('"a.py", ', "")) is not None


NEW_FIXTURE = "\n\n@pytest.fixture\ndef extra() -> int:\n    return 1\n"


@pytest.mark.parametrize(
    "new",
    [
        CONF_OLD.replace("    apply_pytest_admission(config)\n", ""),  # the admission call removed
        CONF_OLD.replace("def harness_auth_headers", "def harness_headers"),  # a fixture renamed
        CONF_OLD.replace("def pytest_configure", "def pytest_configure_x"),  # a hook renamed
        CONF_OLD.replace("def product_harness_api_key", "def _gone"),  # a fixture removed (renamed away)
        CONF_OLD.split("\n\n@pytest.fixture\ndef harness_auth_headers")[0] + "\n",  # the tail removed
        CONF_OLD.replace('"gate-test-harness-key"', '"other"'),  # a constant edited
        CONF_OLD.replace("import os\n", ""),  # an import removed
        CONF_OLD + NEW_FIXTURE.replace("return 1", "pytest.skip('x')"),
        CONF_OLD + NEW_FIXTURE.replace("return 1", "pytest.importorskip('x')\n    return 1"),
        CONF_OLD + NEW_FIXTURE.replace("@pytest.fixture", "@pytest.mark.xfail\n@pytest.fixture"),
        CONF_OLD + "\n\ndef pytest_ignore_collect(collection_path):\n    return False\n",
        CONF_OLD + "\n\ndef pytest_collection_modifyitems(items):\n    items.clear()\n",
        CONF_OLD + "\n\ndef pytest_runtest_makereport(item, call):\n    return None\n",
        CONF_OLD + '\ncollect_ignore = ["tests/x"]\n',
        CONF_OLD + '\npytest_plugins = ["x"]\n',
        CONF_OLD + "\nprint('runs at collection')\n",
        CONF_OLD + "\nif True:\n    pass\n",
        CONF_OLD + NEW_FIXTURE.replace("return 1", "config_deselect = 1\n    return 1"),
        CONF_OLD + NEW_FIXTURE.replace("return 1", "admission = 0\n    return 1"),
        CONF_OLD + NEW_FIXTURE.replace("return 1", "basetemp = 0\n    return 1"),
        CONF_OLD
        + "\n\n@pytest.fixture(autouse=True)\ndef _quiet(monkeypatch):\n    monkeypatch.setattr('x.y', lambda: None)\n",
        CONF_OLD
        + "\n\n@pytest.fixture(autouse=True)\ndef _quiet():\n    from unittest import mock\n    mock.patch('x')\n",
        "def broken(:\n",  # unparseable new side
    ],
    ids=lambda v: str(v)[-40:].strip().replace("\n", "|"),
)
def test_conftest_weakening_shapes_stay_operator(new: str) -> None:
    assert conf(CONF_OLD, new) is not None


def test_conftest_unparseable_old_side_and_added_or_deleted_file_stay_operator() -> None:
    assert conf("def broken(:\n", CONF_OLD) is not None
    assert verdict("conftest", None, CONF_OLD) is not None  # a new global conftest changes the whole collection
    assert verdict("conftest", CONF_OLD, None) is not None


def test_conftest_new_fixture_and_helper_are_allowed() -> None:
    assert conf(CONF_OLD, CONF_OLD + NEW_FIXTURE + "\n\ndef _helper() -> int:\n    return 2\n") is None
    assert (
        conf(
            CONF_OLD,
            CONF_OLD + "\n\n@pytest.fixture(autouse=True)\ndef _env(monkeypatch):\n    monkeypatch.setenv('A', 'b')\n",
        )
        is None
    )


# --- historical tickets ----------------------------------------------------------------------------------------------


def ticket(*, notes: str = "- first note", extra: str = "", scope: str = "Do the thing.") -> str:
    return (
        "# T-X-1 - a change\n\n"
        f"## Scope\n\n{scope}\n\n"
        "## Plan digest\n\nPlan digest: 7d65eaa2\n\n"
        "## Approved\n\nApproved: operator-delegate @ 2026-12-04T19:27:29+01:00\nDelegation: record@73e6\n\n"
        f"## Qualification session\n\n{notes}\n\n"
        f"{extra}"
        "## Lifecycle state\n\nin_progress\n\n"
        "## Review\n\nReview: PASS @ 8331c1df\nReviewer session: cli_1\n"
    )


def test_ticket_evidence_edit_and_new_section_are_recognized() -> None:
    old = ticket()
    assert verdict("ticket", old, ticket(notes="- first note, extended with a replay result")) is None  # real change 1
    appended = ticket(extra="## Held-row disposition and defect runs (2026-12-10)\n\n- NT-1 stays held.\n\n")
    assert verdict("ticket", old, appended) is None  # real change 2
    assert verdict("ticket", old, old.replace("in_progress", "closed")) is None


@pytest.mark.parametrize(
    "new",
    [
        ticket().replace("Approved: operator-delegate", "Approved: someone-else"),  # a changed approval
        ticket().replace("Plan digest: 7d65eaa2", "Plan digest: ffff"),  # a changed digest
        ticket().replace("Review: PASS @ 8331c1df", "Review: PASS @ 9999"),
        ticket().replace("## Review\n\n", "## Review\n\nReview: PASS @ 1234\n"),  # an added approval line
        ticket(notes="- note\nApproved: me @ now"),  # an approval line in an open section
        ticket(scope="Do more."),  # the criteria section
        ticket().replace("## Scope", "## Write set"),  # a renamed section
        ticket().replace("## Lifecycle state\n\nin_progress\n\n", ""),  # a removed section
        ticket().replace("# T-X-1 - a change", "# T-X-2 - other"),  # the title block
        ticket(extra="## Authorization\n\nGranted.\n\n"),  # an added protected section
        ticket(extra="## Operator decision\n\nGranted.\n\n"),
    ],
)
def test_ticket_changes_to_criteria_or_approval_stay_operator(new: str) -> None:
    assert verdict("ticket", ticket(), new) is not None


def test_ticket_new_file_deleted_file_and_plan_files() -> None:
    assert verdict("ticket", None, "# T-X-3 - a note\n\n## Scope\n\nDo it.\n") is None
    assert verdict("ticket", None, ticket()) is not None  # approval lines in a new ticket
    assert verdict("ticket", ticket(), None) is not None
    assert am.classifier_kind("governance/tickets/plans/PLAN_T-X-1.md") == "none"
    assert verdict("none", "a", "b") == "no classifier"
    assert am.classifier_kind("governance/tickets/T-X-1.md") == "ticket"


# --- the tier of the four real file lists, under the proposed policy -------------------------------------------------

PR_1414 = [
    "docs/project/maintainers/qualification/arch_freeze_program/KNOWN_RED_REGISTER.md",
    REGISTER,
    "tests/unit/docs/test_known_red_classification.py",
]
PR_1415 = [
    "docs/project/maintainers/qualification/AFS_W3_09_FC4_RED_FIRST_EVIDENCE.md",
    "governance/tickets/T-IGX-043-D.md",
    "tests/unit/distributed/test_sqlite_kv_pin_cross_process_restart.py",
]
PR_1416 = ["governance/tickets/T-IGX-065-A.md", "tests/unit/campaign_b/_pt_t01_matrix.py"]
PR_1420 = [
    *(f"applications/{a}/.env.example" for a in ("dispute_sim", "governed_contractor", "legal", "local_workspace")),
    "applications/research_application/.env.example",
    "applications/local_workspace_application/README.md",
    "applications/local_workspace_application/scripts/build-local-docker.bat",
    "applications/local_workspace_application/scripts/lkw_env_signing_key.py",
    "applications/local_workspace_application/scripts/run-lkw-product-quickstart.py",
    "conftest.py",
    "intergrax/applications/_shared/harness_host_runtime.py",
    "intergrax/applications/_shared/security_assembly_resolver.py",
    "intergrax/scaffold/application_configuration_doc.py",
    "tests/integration/applications/architecture/harden_1c_restart_proof_worker.py",
    "tests/unit/applications/local_workspace_application/test_lkw_product_quickstart.py",
    "tests/unit/applications/test_rw_supply_host_strict_security_composition.py",
]


class Tree:
    """A git runner over two in-memory trees: merge-base ``base`` and ``HEAD`` (a fixed sha)."""

    HEAD = "a" * 40

    def __init__(self, before: dict[str, str], after: dict[str, str]) -> None:
        self.before, self.after, self.calls = before, after, []

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        self.calls.append(cmd)
        if cmd[:2] == ["git", "merge-base"]:
            return 0, "base\n", ""
        if cmd[:2] == ["git", "show"] and ":" in cmd[2]:
            rev, path = cmd[2].split(":", 1)
            if path == am.POLICY_REL:
                return 0, POLICY, ""
            side = self.before if rev == "base" else self.after
            return (0, side[path], "") if path in side else (128, "", "missing")
        if cmd[:2] == ["git", "ls-tree"]:
            side = self.before if cmd[3] == "base" else self.after
            return 0, (cmd[-1] + "\n") if cmd[-1] in side else "", ""
        if cmd[:2] == ["git", "rev-parse"]:
            return 0, self.HEAD + "\n", ""
        if cmd[:3] == ["git", "diff", "--name-only"]:
            return 0, "\n".join(sorted({*self.before, *self.after})) + "\n", ""
        if cmd[:2] in (["git", "fetch"], ["git", "status"]):
            return 0, "", ""
        return 125, "", f"unexpected {cmd}"


def overall(files: list[str], tree: Tree, policy: am.Policy) -> tuple[str, dict[str, str]]:
    tiers, _, top = am.tier_report(tree, files, policy=policy, head=tree.HEAD)
    return top, {p: t for p, t in tiers.items() if t != "product"}


def test_pr_1414_register_change_is_elevated_not_operator() -> None:
    old, new = register_pair()
    top, raised = overall(PR_1414, Tree({REGISTER: old}, {REGISTER: new}), with_tiers())
    assert (top, raised) == ("elevated", {REGISTER: "elevated"})  # before the classifier: "top-level keys differ"


def test_pr_1414_a_weakened_register_is_operator() -> None:
    old, new = register_pair()
    weak = edited(new, lambda d: d["rows"][1].update(expires="2099-01-01"))
    assert overall(PR_1414, Tree({REGISTER: old}, {REGISTER: weak}), with_tiers())[0] == "operator"


@pytest.mark.parametrize(("files", "path"), [(PR_1415, PR_1415[1]), (PR_1416, PR_1416[0])])
def test_pr_1415_and_1416_ticket_edits_are_elevated(files: list[str], path: str) -> None:
    before = {path: ticket()}
    ok = Tree(before, {path: ticket(notes="- first note, extended")})
    assert overall(files, ok, with_tiers()) == ("elevated", {path: "elevated"})
    bad = Tree(before, {path: ticket(scope="Do more.")})
    assert overall(files, bad, with_tiers())[0] == "operator"


def test_pr_1420_conftest_addition_is_elevated_and_a_removed_fixture_is_operator() -> None:
    tree = Tree({"conftest.py": CONF_OLD}, {"conftest.py": CONF_REAL_NEW})
    top, raised = overall(PR_1420, tree, with_tiers())
    assert top == "elevated"
    assert raised == {
        "conftest.py": "elevated",
        "intergrax/applications/_shared/security_assembly_resolver.py": "elevated",
    }
    weak = Tree(
        {"conftest.py": CONF_OLD}, {"conftest.py": CONF_OLD.replace("    apply_pytest_admission(config)\n", "")}
    )
    assert overall(PR_1420, weak, with_tiers())[0] == "operator"


def test_unchanged_operator_surfaces_stay_operator_under_the_proposed_policy() -> None:
    policy = with_tiers()
    for path in (
        "tests/unit/governance/conftest.py",
        "tests/qualification/conftest.py",
        "tests/integration/conftest.py",
        "testing_support/pytest_temp_root.py",
        "governance/merge_policy/protected_paths.yaml",
        "governance/tickets/plans/PLAN_T-X-1.md",  # elevated entry, but no classifier: see the classifier tests
        "scripts/hooks/x.py",
        "agent-env/rules/x.md",
        ".github/workflows/unit-tests.yml",
        "intergrax/runtime/security/x.py",
        "applications/a/.env",
    ):
        expected = "elevated" if path.startswith("governance/tickets/plans/") else "operator"
        assert am.path_tier(path, policy) == expected, path


def test_the_proposed_policy_is_valid_and_keeps_authority_paths_out_of_elevated() -> None:
    policy = with_tiers()
    assert all(not am.is_protected(e, [a]) for e in policy.elevated for a in am.AUTHORITY_PATHS)
    with pytest.raises(ValueError, match="authority path"):
        am.load_policy(POLICY.replace("elevated:\n", "elevated:\n  - scripts/hooks/x.py\n", 1))


# --- the read-only tier command --------------------------------------------------------------------------------------


def test_tier_command_reports_paths_and_the_raising_ones(capsys: pytest.CaptureFixture[str]) -> None:
    lines: list[str] = []
    code = am.tier_main(["--paths", "docs/a.md", "scripts/hooks/x.py", REGISTER], run=Tree({}, {}), out=lines.append)
    assert code == 0
    assert "operator  scripts/hooks/x.py" in lines and "product   docs/a.md" in lines
    assert lines[-1] == "overall: operator; raised by: scripts/hooks/x.py"


def test_tier_command_diff_runs_the_content_classifiers() -> None:
    old, new = register_pair()
    lines: list[str] = []
    assert am.tier_main(["--diff"], run=Tree({REGISTER: old}, {REGISTER: new}), out=lines.append) == 0
    assert lines[-1].startswith("overall: elevated")
    weak = edited(new, lambda d: d.pop("rows"))
    lines.clear()
    assert am.tier_main(["--diff"], run=Tree({REGISTER: old}, {REGISTER: weak}), out=lines.append) == 0
    assert lines[-1] == f"overall: operator; raised by: {REGISTER}"
    assert "not recognized as non-weakening" in "\n".join(lines)


def test_tier_command_only_reads() -> None:
    tree = Tree({}, {})
    am.tier_main(["--paths", "docs/a.md"], run=tree, out=lambda _: None)
    assert {c[1] for c in tree.calls} <= {"fetch", "show"}
    assert all("--force" not in c and "-f" not in c for c in tree.calls)


def test_tier_command_needs_input_and_fails_closed_on_a_tool_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        am.tier_main([], run=Tree({}, {}), out=lambda _: None)
    assert am.tier_main(["--paths", "a"], run=lambda cmd: (128, "", "boom"), out=lambda _: None) == am.EXIT_TOOL
    assert "tier" in capsys.readouterr().err
