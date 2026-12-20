# © Artur Czarnecki. All rights reserved.
"""Content classifiers of the v2 (default-allow) policy: the elevated ``check:`` entries each sit behind one classifier.

Both directions per checked path: a recognized non-weakening change is elevated; a weakening, unparseable or unknown
shape is Operator tier. The Control Plane paths stay Operator tier, everything unlisted is ordinary.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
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
CHECKED = [RED, DISP, f"{Q}enterprise_debt_register/register.jsonl"]
ELEVATED_PATHS = [
    *CHECKED,
    f"{Q}enterprise_debt_register/new.jsonl",
    f"{Q}schemas/x.json",
    AUDIT,
    RW,  # verified by the ARCH-FREEZE phase checks
    BIND,
    f"{AF}held_path_freeze.v1.json",  # enforced by CI
]
ORDINARY_PATHS = [
    RESULT,
    f"{Q}iiac_evidence/x.json",
    f"{Q}examples/x.json",
    f"{Q}ARCH_FREEZE_SHA_LADDER.md",
    f"{Q}ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md",
    f"{Q}PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md",
    f"{Q}ent_audit_x/od_ent_02_compensating.v1.json",
    f"{AF}SOURCES.sha256",
    f"{AF}mep-af2_v2.1.md",
    f"{AF}operator_x.md",
    f"{AF}manifests/layer_manifest.draft.json",
    f"{AF}continuation/RED_FIRST_V5_RED_CLASSES_PACKET.md",
    "docs/project/technical/devos/README.md",
    "docs/project/technical/guides/AGENT_INSTRUCTIONS.md",
    "docs/project/maintainers/bootstrap/x.txt",
    "scripts/anything.py",
]
OPERATOR_PATHS = [
    f"{Q}IIAC_POLICY_ACTIVATION_RECORD.json",
    f"{Q}INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md",
    DEBT,
    "governance/POLICY-HIERARCHY.md",
    "governance/merge_policy/protected_paths.yaml",
]


def policy() -> am.Policy:
    return am.load_policy(POLICY)


@pytest.mark.parametrize("path", ELEVATED_PATHS)
def test_elevated_paths_stay_elevated(path: str) -> None:
    assert am.path_tier(path, policy()) == "elevated"


@pytest.mark.parametrize("path", ORDINARY_PATHS)
def test_paths_without_an_entry_are_ordinary(path: str) -> None:
    assert am.path_tier(path, policy()) == "ordinary"


@pytest.mark.parametrize("path", OPERATOR_PATHS)
def test_control_plane_paths_stay_operator(path: str) -> None:
    assert am.path_tier(path, policy()) == "operator"


CHECK_KINDS_BY_PATH = {
    RED: "known_red",
    DISP: "drift",
    f"{Q}enterprise_debt_register/register.jsonl": "debt",
    "pyproject.toml": "pyproject",
    "uv.lock": "lock",
}


def test_the_content_dependent_entries_name_their_classifier() -> None:
    data = yaml.safe_load(POLICY)
    checks = {e["path"]: e["check"] for e in data["elevated"] if "check" in e}
    for path, kind in CHECK_KINDS_BY_PATH.items():
        assert checks.get(path) == kind, path
    assert {*checks.values()} <= set(am.CHECK_KINDS)
    assert not [e for e in data["operator_reserved"] if "check" in e]


def test_the_policy_keeps_its_operator_reservations() -> None:
    reserved = set(policy().reserved)
    for path in (
        "governance/merge_policy/",
        "governance/agent-control-plane/",
        "scripts/hooks/",
        "scripts/governance/igx_gov/",
        ".github/workflows/",
        "AGENTS.md",
        "CLAUDE.md",
        "agent-env/rules/intergrax-core.md",
    ):
        assert path in reserved, path
    assert "tests/unit/governance/" in policy().elevated
    for gone in ("never", "protected", "mergeable"):
        assert not hasattr(policy(), gone), gone


def test_a_v1_policy_is_refused() -> None:
    data = yaml.safe_load(POLICY)
    data["schema"] = "intergrax.agent_merge_policy.v1"
    data["never_agent_mergeable"] = ["x/"]
    with pytest.raises(ValueError, match="schema mismatch"):
        am.load_policy(yaml.safe_dump(data))


@pytest.mark.parametrize("check", ["register", "refresh", "result", "new_file", "nonsense"])
def test_an_unknown_check_makes_the_policy_invalid(check: str) -> None:
    text = POLICY.replace("elevated:\n", f"elevated:\n  - {{path: x/unknown.json, why: t, check: {check}}}\n", 1)
    with pytest.raises(ValueError, match="unknown or misplaced check"):
        am.load_policy(text)


def test_a_check_on_an_operator_entry_makes_the_policy_invalid() -> None:
    text = POLICY.replace(
        "operator_reserved:\n", "operator_reserved:\n  - {path: x/y.json, why: t, check: known_red}\n", 1
    )
    with pytest.raises(ValueError, match="unknown or misplaced check"):
        am.load_policy(text)


@pytest.mark.parametrize("pattern", ["*security*", "*secret*", "docs/*delegation*", "tests/*qualification*"])
def test_a_name_word_pattern_is_refused(pattern: str) -> None:
    text = POLICY.replace("elevated:\n", f"elevated:\n  - {{path: '{pattern}', why: t}}\n", 1)
    with pytest.raises(ValueError, match="name-word pattern"):
        am.load_policy(text)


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
    assert verdict("known_red", old, old) is None
    assert verdict("known_red", old, edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="run @ abc")) is None
    assert verdict("known_red", old, edit_row(old, "KR-02", status="FIXED")) is None  # NARROWED -> FIXED on a FIX row
    assert verdict("known_red", old, edit_row(old, "KR-01", nodes=["a::1"])) is None  # one failing node fewer
    assert verdict("known_red", old, edit_row(old, "KR-01", note="clarified")) is None


@pytest.mark.parametrize("proof", ["PENDING", "QUOTED", "n/a", "", None, "proven_here", "UNKNOWN_X"])
def test_proven_env_needs_the_registers_own_env_proof(proof: str | None) -> None:
    old = edit_row(register(), "KR-01", env_proof=proof)
    new = edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="run @ abc")
    assert verdict("known_red", old, new) is not None
    assert "env_proof" in (verdict("known_red", old, new) or "")


def test_proven_env_follows_the_requirement_written_in_the_register() -> None:
    values = {"PROVEN-ENV": "disposition stays ENV; env_proof is CITED_RUN", "FIXED": "disposition stays FIX; g"}
    old = edit_row(register(status_values=values), "KR-01", env_proof="PROVEN_HERE")
    new = edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="x")
    assert verdict("known_red", old, new) is not None
    old = edit_row(old, "KR-01", env_proof="CITED_RUN")
    assert verdict("known_red", old, edit_row(old, "KR-01", status="PROVEN-ENV", evidence_delta="x")) is None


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
        lambda t: json.dumps({**json.loads(t), "extra": 1}),  # a new top-level key that is not a meta_ annotation
        lambda t: json.dumps({**json.loads(t), "extra": {"a": 1}}),  # a nested new top-level value
        lambda t: json.dumps({**json.loads(t), "exemptions": 1}),  # a new top-level key that names an exemption
        lambda t: "{not json",
        lambda t: "[]",
    ],
)
def test_register_weakening_or_unknown_shapes_are_not_recognized(mutate) -> None:  # noqa: ANN001
    old = register()
    assert verdict("known_red", old, mutate(old)) is not None


def test_register_status_cannot_be_lowered() -> None:
    old = edit_row(register(), "KR-02", status="FIXED")
    assert verdict("known_red", old, edit_row(old, "KR-02", status="NARROWED")) == "row KR-02: status lowered"


def test_register_unparseable_old_side_is_not_recognized() -> None:
    assert verdict("known_red", "{broken", register()) is not None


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


@pytest.mark.parametrize("kind", ["refresh", "result", "new_file", "register"])
def test_the_removed_classifier_kinds_recognize_nothing(kind: str) -> None:
    """Refresh, result, new-file and register were removed by design: the files are ordinary now, and a policy cannot
    name them (``load_policy`` refuses the check); a stale kind never turns a change into a non-weakening one."""
    old = json.dumps({"generated_at": "t1", "tickets": [{"id": "T1"}]})
    new = json.dumps({"generated_at": "t2", "tickets": [{"id": "T1"}]})
    assert verdict(kind, old, new) == "no classifier"
    assert verdict(kind, None, new) is not None
    assert verdict(kind, old, None) is not None


@pytest.mark.parametrize(("path", "tier"), [(RW, "elevated"), (BIND, "elevated"), (RESULT, "ordinary")])
def test_a_former_refresh_or_result_file_is_ordinary_and_never_hides_a_control_plane_path(path: str, tier: str) -> None:
    assert am.path_tier(path, policy()) == tier
    pr = G.elevated_pr(files=[{"path": path}, {"path": "scripts/hooks/x.py"}])
    v = am.evaluate(TreeRunner(pr, {}, {}), policy(), pr, expect_sha=G.HEAD, session=G.MERGER)
    assert v.operator_paths == ["scripts/hooks/x.py"] and v.tier == "operator" and v.code == am.EXIT_HUMAN


@pytest.mark.parametrize("kind", ["known_red", "drift", "debt", "decisions"])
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


DEBT_REGISTER = f"{Q}enterprise_debt_register/register.jsonl"


def test_a_new_file_under_a_plain_elevated_entry_is_elevated_a_checked_file_added_or_deleted_is_operator() -> None:
    assert decide(AUDIT, None, "# new").tier == "elevated" and decide(AUDIT, None, "# new").operator_paths == []
    assert decide(DEBT_REGISTER, None, "{}").operator_paths == [DEBT_REGISTER]  # a checked file: added
    assert decide(DEBT_REGISTER, "{}", None).operator_paths == [DEBT_REGISTER]  # a checked file: deleted
    assert decide(DEBT, "{}", "{} ").operator_paths == [DEBT]  # a reserved file: any change


def test_a_failed_base_read_of_a_checked_file_is_never_a_recognized_change() -> None:
    class Broken(TreeRunner):
        def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
            if list(cmd)[:2] == ["git", "show"] and str(cmd[2]).startswith("base:"):
                return 128, "", "boom"
            return super().__call__(cmd)

    pr = G.elevated_pr(files=[{"path": RED}])
    old = register()
    v = am.evaluate(Broken(pr, {RED: old}, {RED: old}), policy(), pr, expect_sha=G.HEAD, session=G.MERGER)
    assert v.operator_paths == [RED] and v.code == am.EXIT_HUMAN


def test_a_moved_path_beside_an_operator_path_keeps_the_operator_decision() -> None:
    pr = G.elevated_pr(files=[{"path": RED}, {"path": "scripts/hooks/x.py"}])
    old = register()
    runner = TreeRunner(pr, {RED: old}, {RED: old})
    v = am.evaluate(runner, policy(), pr, expect_sha=G.HEAD, session=G.MERGER)
    assert v.operator_paths == ["scripts/hooks/x.py"] and v.tier == "operator"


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
            expect_tier="ordinary",
        )
        == am.EXIT_OK
    )
    assert "tier ordinary" in capsys.readouterr().out


def test_register_terminal_statuses_do_not_swap() -> None:
    fixed = edit_row(register(), "KR-02", status="FIXED")
    assert verdict("known_red", fixed, edit_row(fixed, "KR-02", status="PROVEN-ENV", evidence_delta="x")) is not None
    proven = edit_row(edit_row(register(), "KR-01", status="PROVEN-ENV"), "KR-01", evidence_delta="x")
    assert verdict("known_red", proven, edit_row(proven, "KR-01", status="FIXED")) is not None
    assert verdict("known_red", fixed, edit_row(fixed, "KR-02", evidence_delta="newer run")) is None  # same status kept


def test_register_pairing_comes_from_the_registers_own_status_values() -> None:
    old = register()
    flipped = json.loads(old)
    flipped["status_values"]["FIXED"] = "disposition stays ENV; reversed on purpose"
    old_text, new_text = json.dumps(flipped), edit_row(json.dumps(flipped), "KR-01", status="FIXED", evidence_delta="x")
    assert verdict("known_red", old_text, new_text) is None  # the pairing follows the register
    broken = {**json.loads(old), "status_values": {"FIXED": 3, "NARROWED": "n", "PROVEN-ENV": "p"}}
    assert verdict("known_red", json.dumps(broken), edit_row(json.dumps(broken), "KR-02", status="FIXED")) is not None


# R1: the fields the known-red content gate couples to a status transition move with that transition, and only so.
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def coupled(**row: object) -> str:
    base = {"id": "KR-05", "disposition": "ENV", "red_class": "PENDING-ENV", "env_proof": "PENDING",
            "pending_reason": "no proving run yet", "class_basis": "ENV by cause", "nodes": ["c::1"],
            "measured_red_count": 1, "afs_task": "AFS-W3-22"}  # fmt: skip
    return register([{**base, **row}])


def test_pending_env_to_proven_env_with_its_coupled_fields_is_elevated() -> None:
    old = coupled()
    new = edit_row(old, "KR-05", status="PROVEN-ENV", red_class="PROVEN-ENV", env_proof="PROVEN_HERE",
                   pending_reason=None, class_basis="proving run at abc", measured_red_count=0,
                   evidence_delta="run @ abc: green")  # fmt: skip
    assert verdict("known_red", old, new) is None


def test_fix_open_to_fixed_with_its_coupled_fields_is_elevated() -> None:
    old = coupled(disposition="FIX", red_class="FIX-OPEN", env_proof="n/a", pending_reason=None)
    new = edit_row(old, "KR-05", status="FIXED", red_class="FIXED", class_basis="fixed by PR 1", measured_red_count=0,
                   evidence_delta="green @ abc")  # fmt: skip
    assert verdict("known_red", old, new) is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"red_class": "PROVEN-ENV"}, "without a raised status"),  # (c) a reclassification without a transition
        ({"class_basis": "rewritten"}, "without a raised status"),
        ({"pending_reason": None}, "without a raised status"),
        ({"until_task": "AFS-W9-01"}, "without a raised status"),  # until_task moves only with a closure
        ({"env_proof": "PROVEN_HERE"}, "without a raised status"),  # (e) a proof claimed without evidence
        ({"measured_red_count": 3}, "rose"),  # (d) a count that rises
        ({"measured_red_count": True}, "not a non-negative count"),
        ({"afs_task": "AFS-W4-02"}, "'afs_task' changed"),  # (f) a re-owned row
        ({"status": "PROVEN-ENV", "evidence_delta": "x", "red_class": "OUT", "env_proof": "PROVEN_HERE"}, "follow"),
        ({"status": "PROVEN-ENV", "evidence_delta": "x", "env_proof": "QUOTED"}, "env_proof"),
        (
            {
                "status": "PROVEN-ENV",
                "evidence_delta": "x",
                "env_proof": "PROVEN_HERE",
                "measured_red_count": 1,
                "class_basis": "y",
            },
            None,
        ),  # fmt: skip  # unchanged count: accepted here, the content gate refuses it
        (
            {"status": "PROVEN-ENV", "evidence_delta": "x", "env_proof": "PROVEN_HERE", "class_basis": "waived"},
            "naming no decision",
        ),  # fmt: skip
        (
            {
                "status": "PROVEN-ENV",
                "evidence_delta": "x",
                "env_proof": "PROVEN_HERE",
                "class_basis": "the Operator decision tolerates it",
            },
            "naming no decision",
        ),  # fmt: skip
        (
            {
                "status": "PROVEN-ENV",
                "evidence_delta": "x",
                "env_proof": "PROVEN_HERE",
                "measured_red_count": 0,
                "pending_reason": "still pending",
            },
            "removed",
        ),  # fmt: skip
        (
            {
                "status": "PROVEN-ENV",
                "evidence_delta": "x",
                "env_proof": "PROVEN_HERE",
                "measured_red_count": 0,
                "until_task": "AFS-W9-01",
            },
            "removed",
        ),  # fmt: skip  # a closing row may not keep or set until_task
        ({"status": "FIXED", "evidence_delta": "x", "red_class": "FIXED"}, "needs disposition FIX"),
    ],
)
def test_a_coupled_field_moves_only_with_its_transition(change: dict, reason: str | None) -> None:
    old = coupled()
    found = verdict("known_red", old, edit_row(old, "KR-05", **change))
    if reason is None:
        assert found is None
    else:
        assert found is not None and reason in found, found


def test_until_task_is_dropped_only_together_with_a_closure() -> None:
    old = coupled(until_task="AFS-W9-01")
    closed = edit_row(old, "KR-05", status="PROVEN-ENV", red_class="PROVEN-ENV", env_proof="PROVEN_HERE",
                      pending_reason=None, until_task=None, class_basis="proving run at abc",
                      measured_red_count=0, evidence_delta="run @ abc: green")  # fmt: skip
    assert verdict("known_red", old, closed) is None
    alone = verdict("known_red", old, edit_row(old, "KR-05", until_task=None))
    assert alone is not None and "'until_task' changed without a raised status" in alone, alone


@pytest.mark.parametrize("change", [{"until_task": None}, {"until_task": "AFS-W9-02"}])
def test_until_task_does_not_move_with_a_narrowing_that_is_not_a_closure(change: dict) -> None:
    old = coupled(disposition="FIX", red_class="FIX-OPEN", env_proof="n/a", pending_reason=None,
                  until_task="AFS-W9-01")  # fmt: skip
    base = {"status": "NARROWED", "red_class": "NARROWED", "evidence_delta": "n", "measured_red_count": 1}
    assert verdict("known_red", old, edit_row(old, "KR-05", **base)) is None  # the narrowing itself is accepted
    found = verdict("known_red", old, edit_row(old, "KR-05", **base, **change))
    assert found is not None and "'until_task'" in found and "closes" in found, found


def test_until_task_is_not_replaced_during_a_closure_but_may_be_dropped() -> None:
    old = coupled(until_task="AFS-W9-01")
    closed = {
        "status": "PROVEN-ENV",
        "red_class": "PROVEN-ENV",
        "env_proof": "PROVEN_HERE",
        "pending_reason": None,
        "class_basis": "proving run at abc",
        "measured_red_count": 0,
        "evidence_delta": "run @ abc: green",
    }
    replaced = verdict("known_red", old, edit_row(old, "KR-05", **closed, until_task="AFS-W9-02"))
    assert replaced is not None and "'until_task'" in replaced, replaced
    assert verdict("known_red", old, edit_row(old, "KR-05", **closed, until_task=None)) is None


def test_a_closing_status_needs_a_zero_measured_count() -> None:
    old = coupled(disposition="FIX", red_class="NARROWED", status="NARROWED", evidence_delta="n", env_proof="n/a",
                  measured_red_count=2)  # fmt: skip
    new = edit_row(old, "KR-05", status="FIXED", red_class="FIXED", measured_red_count=1, evidence_delta="g")
    assert "closes the row" in (verdict("known_red", old, new) or "")
    assert verdict("known_red", old, edit_row(new, "KR-05", measured_red_count=0)) is None


def _content_gate():  # noqa: ANN202
    path = ROOT / "tests" / "unit" / "docs" / "test_known_red_classification.py"
    spec = importlib.util.spec_from_file_location("known_red_content_gate", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _close(row: dict, gate) -> dict:  # noqa: ANN001
    """The closing transition the content gate defines for this row's disposition, with its evidence."""
    target = "FIXED" if row.get("disposition") == "FIX" else "PROVEN-ENV"
    new = {**row, "status": target, "red_class": target, "evidence_delta": "run @ 0123abc: the registered nodes pass",
           "class_basis": "proving run at 0123abc"}  # fmt: skip
    new.pop("pending_reason", None)
    new.pop("until_task", None)  # a closed row is no longer expected red until a task
    if "measured_red_count" in row:
        new["measured_red_count"] = 0
    if target == "PROVEN-ENV":
        new["env_proof"] = "PROVEN_HERE"
    assert gate.classification_errors([new]) == [], gate.classification_errors([new])
    return new


def test_contract_every_closure_the_content_gate_accepts_is_elevated_in_the_guard() -> None:
    """(g) Binds the content gate to the guard: a correct closure of any open row of the real register is never
    Operator tier, so a schema change of one side without the other fails here, not at merge time. The live
    register may have no open row left, so the recorded register (the last state with an open row, KR-08 at
    45e2b73cb) is replayed too, and at least one row must be replayed in total."""
    gate = _content_gate()
    registers = [
        json.loads((ROOT / RED).read_text(encoding="utf-8")),
        json.loads((FIXTURES / "known_red_open_row_replay.json").read_text(encoding="utf-8")),
    ]
    replayed = 0
    for data in registers:
        open_rows = [r for r in data["rows"] if r.get("red_class") in gate.FIX_TASK_CLASSES]
        for row in open_rows:
            if row.get("disposition") not in ("FIX", "ENV"):
                continue
            after = {**data, "rows": [_close(r, gate) if r is row else r for r in data["rows"]]}
            counts: dict[str, int] = {}
            for r in after["rows"]:
                counts[r["red_class"]] = counts.get(r["red_class"], 0) + 1
            after["afs_classification"] = {**data["afs_classification"], "counts": counts}
            assert verdict("known_red", json.dumps(data), json.dumps(after)) is None, row["id"]
            replayed += 1
    assert replayed, "no open FIX/ENV row to replay in the live or the recorded register"


def test_contract_what_the_content_gate_refuses_never_passes_as_a_closure() -> None:
    """The other direction: a closure the gate refuses (OUT without a decision) is not elevated either."""
    gate = _content_gate()
    old = coupled()
    new = edit_row(old, "KR-05", status="PROVEN-ENV", red_class="OUT", env_proof="PROVEN_HERE", evidence_delta="x")
    assert gate.classification_errors([json.loads(new)["rows"][0]])
    assert verdict("known_red", old, new) is not None


def test_replay_pr_1594_confirmed_fixes_and_env_proofs_are_elevated() -> None:
    """(h) EXP-04: PR #1594 confirmed fixes and ENV proofs; the guard sent it to the Operator ('class_basis')."""
    data = json.loads((FIXTURES / "pr1594_known_red_replay.json").read_text(encoding="utf-8"))
    assert verdict("known_red", json.dumps(data["before"]), json.dumps(data["after"])) is None


def test_replay_pr_1594_with_one_lowered_row_stays_operator() -> None:
    data = json.loads((FIXTURES / "pr1594_known_red_replay.json").read_text(encoding="utf-8"))
    after = data["after"]
    row = next(r for r in after["rows"] if r["id"] == "KR-22")
    row["afs_task"] = "AFS-W4-02"
    assert verdict("known_red", json.dumps(data["before"]), json.dumps(after)) is not None


# R2: one evidence label line in an unlabelled decision register is technical metadata.
DECISIONS = "# R register\n\n| ID | Decision | Status | Notes |\n|---|---|---|---|\n| D-1 | keep X | DECIDED | n |\n"
LIVE = "**EDER label:** `LIVE`"
SNAP = "**EDER label:** `SNAPSHOT_AS_OF_" + "a" * 40 + "`"


def with_label(text: str, *lines: str) -> str:
    head, rest = text.split("\n\n", 1)
    return head + "\n\n" + "".join(f"{line}\n\n" for line in lines) + rest


@pytest.mark.parametrize("label", [LIVE, SNAP])
def test_an_evidence_label_added_to_an_unlabelled_register_is_elevated(label: str) -> None:
    assert verdict("decisions", DECISIONS, with_label(DECISIONS, label)) is None


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (with_label(DECISIONS, LIVE), with_label(DECISIONS, SNAP)),  # a changed label
        (with_label(DECISIONS, LIVE), DECISIONS),  # a removed label
        (with_label(DECISIONS, LIVE), with_label(DECISIONS, LIVE, SNAP)),  # a second label
        (DECISIONS, with_label(DECISIONS, LIVE, SNAP)),  # two labels at once
        (DECISIONS, with_label(DECISIONS, LIVE, "Status: DECIDED")),  # a label carrying a decision line
        (DECISIONS, with_label(DECISIONS, "**EDER label:** `DECIDED`")),
        (DECISIONS, with_label(DECISIONS, "**EDER label:** `SNAPSHOT_AS_OF_abc`")),  # not an exact commit
        (DECISIONS, with_label(DECISIONS, LIVE + " (accepted)")),
    ],
)
def test_anything_beyond_one_new_label_stays_operator(old: str, new: str) -> None:
    assert verdict("decisions", old, new) is not None


def test_replay_pr_1603_evidence_labels_are_elevated() -> None:
    """EXP-04: PR #1603 added only EDER label lines; the guard sent it to the Operator ('text was added')."""
    data = json.loads((FIXTURES / "pr1603_decision_register_replay.json").read_text(encoding="utf-8"))
    for name, pair in data["registers"].items():
        assert verdict("decisions", pair["before"], pair["after"]) is None, name


# An appended decision row records an Operator chat decision; changing or removing a recorded one stays reserved.
NEW_ROW = "| D-2 | adopt Y | DECIDED | Operator chat 2026-12-20 |\n"


def test_an_appended_decision_row_is_elevated() -> None:
    assert verdict("decisions", DECISIONS, DECISIONS + NEW_ROW) is None


@pytest.mark.parametrize(
    "new",
    [
        DECISIONS.replace("keep X", "keep Z"),  # a reworded decision
        DECISIONS.replace("| D-1 | keep X | DECIDED | n |\n", ""),  # a removed decision
        DECISIONS + "| D-1 | keep Z | DECIDED | n |\n",  # a second row under an existing ID
        DECISIONS + NEW_ROW + "Text after the table.\n",  # prose added
    ],
)
def test_changing_a_recorded_decision_stays_operator(new: str) -> None:
    assert verdict("decisions", DECISIONS, new) is not None
