# © Artur Czarnecki. All rights reserved.
"""Guarded merge: the register extension allowlist, the tier of global fixtures and tickets, the read-only ``tier``
command. Every rule of the allowlist has a negative case; the cases use neutral names."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from scripts.governance import agent_merge as am

ROOT = Path(__file__).resolve().parents[3]
POLICY = (ROOT / am.POLICY_REL).read_text(encoding="utf-8")
Q = "docs/project/maintainers/qualification/"
REGISTER = f"{Q}arch_freeze_program/known_red_register.v1.json"


def policy() -> am.Policy:
    return am.load_policy(POLICY)


# --- the register: pure structure extensions only --------------------------------------------------------------------


def base_register() -> dict:
    return {
        "schema": "register.v1",
        "rows": [
            {"id": "A-01", "disposition": "ENV", "env_proof": "PROVEN_HERE", "nodes": ["a::1"], "note": "n"},
            {"id": "A-02", "disposition": "FIX", "nodes": ["b::1", "b::2"], "evidence_delta": "first run"},
            {"id": "A-03", "disposition": "ENV", "evidence_delta": "run"},
        ],
        "status_values": {
            "FIXED": "disposition stays FIX; nodes run green",
            "PROVEN-ENV": "disposition stays ENV; env_proof is PROVEN_HERE with a cited proving run",
            "NARROWED": "disposition unchanged; fewer failing nodes",
        },
    }


def dump(data: dict) -> str:
    return json.dumps(data)


def verdict(new: dict | str, old: dict | str | None = None) -> str | None:
    before = dump(base_register()) if old is None else (old if isinstance(old, str) else dump(old))
    return am.classify_change("register", before, new if isinstance(new, str) else dump(new))


def mutated(fn: Callable[[dict], None]) -> dict:
    data = base_register()
    fn(data)
    return data


def test_clean_top_level_and_row_additions_are_recognized() -> None:
    def grow(d: dict) -> None:
        d["meta_generation"] = 3
        d["meta_tags"] = ["x", "y"]
        d["meta_ratio"] = 0.5
        d["rows"][0]["meta_measured_count"] = 11
        d["rows"][1]["meta_follow_up"] = "next run"
        d["rows"][2]["meta_labels"] = ["l1", 2]

    assert verdict(mutated(grow)) is None
    assert verdict(base_register()) is None


def test_accepted_transitions_stay_accepted() -> None:
    def advance(d: dict) -> None:
        d["rows"][1]["nodes"] = ["b::1"]
        d["rows"][1]["status"] = "NARROWED"
        d["rows"][1]["evidence_delta"] = "second run: one node left"
        d["rows"][2]["note"] = "added note"

    assert verdict(mutated(advance)) is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("status_values"),  # a removed top-level key
        lambda d: d["rows"].pop(),  # a removed row
        lambda d: d["rows"][0].pop("note"),  # a removed row field
        lambda d: d["rows"][0].update(disposition="FIX"),  # a changed decision field
        lambda d: d["rows"][0].update(env_proof="PENDING"),
        lambda d: d.update(schema="register.v2"),  # a changed top-level value
        lambda d: d["rows"][1].update(status="FIXED", disposition="ENV"),  # a status that does not follow the register
        lambda d: d["rows"][2].update(status="PROVEN-ENV"),  # needs a proof the row lacks, and evidence_delta
        lambda d: d["rows"][1].update(evidence_delta=""),
        lambda d: d["rows"][1].update(nodes=["b::1", "b::9"]),  # a failing node added
    ],
)
def test_changes_beyond_extension_stay_operator(mutate: Callable[[dict], None]) -> None:
    assert verdict(mutated(mutate)) is not None


def test_lowered_status_stays_operator() -> None:
    old = mutated(lambda d: d["rows"][1].update(status="FIXED", evidence_delta="run"))
    low = mutated(lambda d: d["rows"][1].update(status="NARROWED", evidence_delta="run"))
    assert verdict(low, old) is not None
    gone = mutated(lambda d: d["rows"][1].update(evidence_delta="run"))
    assert verdict(gone, old) is not None


@pytest.mark.parametrize(
    "name",
    [
        "fixed",
        "mandatory",
        "verdict",
        "gate_rule",
        "id2",
        "env_proof2",  # look-alikes of guarded keys, on rows that lack them
        "negative_test_id",
        "file_scope",
        "nodes_kind",
        "status_v2",
        "exemption",
        "waiver",
        "expires",
        "meta",  # no suffix
        "meta_",
        "Meta_x",  # not lower case
        "meta_X",
        "meta_x\n",  # a trailing newline
        "meta-x",
        "meta x",
        "xmeta_x",
        " meta_x",
        "meta_status",  # a risk word after the prefix
        "meta_status_v2",
        "meta_state",
        "meta_exempt",
        "meta_waiver",
        "meta_expires_at",
        "meta_decision",
        "meta_operator",
        "meta_disposition",
        "meta_skip_nodes",
        "meta_fixed",
        "meta_out_proposal",
        "meta_proposal_out",
        "meta_allow_list",
    ],
)
def test_added_key_that_is_not_a_clean_annotation_is_refused(name: str) -> None:
    assert verdict(mutated(lambda d: d.update({name: 1}))) is not None
    assert verdict(mutated(lambda d: d["rows"][0].update({name: 1}))) is not None


@pytest.mark.parametrize(
    "value",
    [
        {"a": 1},
        [{"a": 1}],
        [[1]],
        {"nested": {"deep": 1}},
        True,
        False,
        None,
        [True],
        [None],
        float("nan"),
        float("inf"),
    ],
)
def test_added_value_that_is_not_a_number_or_text_is_refused(value: object) -> None:
    assert verdict(dump_unsafe(mutated(lambda d: d.update(meta_info=value)))) is not None
    assert verdict(dump_unsafe(mutated(lambda d: d["rows"][0].update(meta_info=value)))) is not None


def dump_unsafe(data: dict) -> str:
    return json.dumps(data, allow_nan=True)


@pytest.mark.parametrize(
    "text",
    [
        "the Operator decided",
        "decision recorded",
        "waived for now",
        "exempt from the run",
        "approved by someone",
        "authorized",
        "out of scope",
        "Out-Of-Scope",
        "OUT",
        " out ",
        "Out",
        " ENV ",  # an existing disposition value, with whitespace and case
        "fix",
        "kept as env on the runner",  # a class word inside a longer string
        "a note, then FIXED later",
        "proven-env here",
        "narrowed",
    ],
)
def test_added_decision_like_or_class_text_is_refused(text: str) -> None:
    assert verdict(mutated(lambda d: d["rows"][0].update(meta_info=text))) is not None
    assert verdict(mutated(lambda d: d.update(meta_info=text))) is not None
    assert verdict(mutated(lambda d: d["rows"][0].update(meta_info=["fine", text]))) is not None


def test_top_level_vocabulary_words_are_class_words() -> None:
    old = mutated(lambda d: d.update(red_kinds=["PENDING", "BLOCKED"]))
    new = mutated(lambda d: d.update(red_kinds=["PENDING", "BLOCKED"]))
    new["rows"][0]["meta_info"] = "still blocked"
    assert verdict(new, old) is not None
    new["rows"][0]["meta_info"] = "waiting for hardware"
    assert verdict(new, old) is None


def test_status_value_variants_are_refused() -> None:
    for value in (" FIXED", "fixed", "Fixed ", "FIXED\n"):
        data = mutated(lambda d, v=value: d["rows"][1].update(status=v, evidence_delta="run"))
        assert verdict(data) is not None


def test_duplicate_json_keys_are_refused() -> None:
    text = dump(base_register())
    assert verdict(text.replace('"schema"', '"extra": 1, "extra": 2, "schema"', 1)) is not None
    assert verdict(text.replace('"nodes": ["a::1"]', '"nodes": ["a::1"], "nodes": []', 1)) is not None
    assert verdict(text, old=text.replace('"schema"', '"extra": 1, "extra": 2, "schema"', 1)) is not None


def test_bool_int_float_confusion_is_refused() -> None:
    old = mutated(lambda d: d.update(flag=True, count=1, ratio=1.0))
    assert verdict(old, old) is None
    for key, value in (("flag", 1), ("count", True), ("count", 1.0), ("ratio", 1), ("ratio", True)):
        assert (
            verdict(mutated(lambda d, k=key, v=value: d.update({"flag": True, "count": 1, "ratio": 1.0, k: v})), old)
            is not None
        )
    row_old = mutated(lambda d: d["rows"][0].update(live=False))
    assert verdict(mutated(lambda d: d["rows"][0].update(live=0)), row_old) is not None


def test_added_row_is_refused() -> None:
    assert verdict(mutated(lambda d: d["rows"].append({"id": "A-09", "disposition": "FIX"}))) is not None
    assert verdict(mutated(lambda d: d["rows"].append({"id": "A-09", "disposition": "ENV"}))) is not None


def test_ids_colliding_after_strip_are_refused() -> None:
    assert verdict(mutated(lambda d: d["rows"].append({"id": " A-01 ", "disposition": "FIX"}))) is not None
    assert verdict(mutated(lambda d: d["rows"][1].update(id="A-01 "))) is not None
    assert verdict(mutated(lambda d: d["rows"][1].update(id=" A-02"))) is not None  # the id field itself changed
    assert verdict(mutated(lambda d: d["rows"][1].update(id=7))) is not None


@pytest.mark.parametrize("bad", ["{not json", "[]", "", "null", "7"])
def test_unparseable_or_wrong_shape_is_refused(bad: str) -> None:
    assert verdict(bad) is not None
    assert verdict(base_register(), old=bad) is not None


def test_rows_must_be_a_list_of_rows() -> None:
    assert verdict(mutated(lambda d: d.update(rows={"A-01": {}}))) is not None
    assert verdict(mutated(lambda d: d.update(rows=[1, 2]))) is not None


def test_a_real_world_shaped_extension_with_nested_and_decision_text_stays_operator() -> None:
    """Shape of an actual agent change: a per-class object and a nested summary at the top level, a proposal-named
    row field and notes that talk about an Operator decision. Each part is refused on its own; nothing is widened."""
    nested = mutated(lambda d: d.update(meta_classes={"A": "text"}, meta_summary={"counts": {"A": 1}}))
    assert verdict(nested) is not None
    unprefixed = mutated(lambda d: d.update(classes="A", afs_task="x"))
    assert verdict(unprefixed) is not None
    proposal = mutated(lambda d: d["rows"][0].update(meta_proposal="PROPOSAL: OUT if the Operator records a decision"))
    assert verdict(proposal) is not None
    note = mutated(lambda d: d["rows"][1].update(meta_pending="Awaits an Operator decision."))
    assert verdict(note) is not None
    clean = mutated(lambda d: d.update(meta_owner="team-a"))
    assert verdict(clean) is None


# --- refresh and result keep their strict behaviour -------------------------------------------------------------------


def test_refresh_and_result_still_refuse_any_unknown_or_removed_key() -> None:
    old = json.dumps({"generated_at": "t1", "tickets": [{"id": "T1"}]})
    assert am.classify_change("refresh", old, json.dumps({"generated_at": "t2", "tickets": [{"id": "T1"}]})) is None
    for kind in ("refresh", "result"):
        for new in (
            {"generated_at": "t1", "tickets": [{"id": "T1"}], "extra": 1},
            {"tickets": [{"id": "T1"}]},
            {"generated_at": "t1", "tickets": [{"id": "T1"}], "note": "n"},
        ):
            assert am.classify_change(kind, old, json.dumps(new)) is not None


# --- tiers of fixtures and tickets are unchanged (Operator) ---------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "conftest.py",
        "tests/conftest.py",
        "tests/unit/conftest.py",
        "governance/tickets/T-X-1.md",
        "governance/tickets/plans/PLAN_T-X-1.md",
    ],
)
def test_global_fixtures_and_tickets_stay_operator(path: str) -> None:
    assert am.path_tier(path, policy()) == "operator"
    assert am.classifier_kind(path) is None


# --- file lists of recent changes: final tiers ------------------------------------------------------------------------

REGISTER_CHANGE = [
    f"{Q}arch_freeze_program/KNOWN_RED_REGISTER.md",
    REGISTER,
    "tests/unit/docs/test_known_red_classification.py",
]
TICKET_EVIDENCE_CHANGE = [
    "docs/project/maintainers/qualification/RED_FIRST_EVIDENCE.md",
    "governance/tickets/T-X-1.md",
    "tests/unit/distributed/test_sqlite_kv_pin_cross_process_restart.py",
]
TICKET_SECTION_CHANGE = ["governance/tickets/T-X-2.md", "tests/unit/campaign_b/_pt_t01_matrix.py"]
FIXTURE_CHANGE = [
    *(f"applications/{a}/.env.example" for a in ("a_app", "b_app", "c_app")),
    "applications/local_workspace_application/README.md",
    "applications/local_workspace_application/scripts/lkw_env_signing_key.py",
    "conftest.py",
    "intergrax/applications/_shared/harness_host_runtime.py",
    "intergrax/applications/_shared/security_assembly_resolver.py",
    "intergrax/scaffold/application_configuration_doc.py",
    "tests/unit/applications/test_rw_supply_host_strict_security_composition.py",
]


class Tree:
    """A git runner over two in-memory trees (merge-base ``base`` and ``HEAD``)."""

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


def raised(files: list[str], tree: Tree) -> tuple[str, dict[str, str]]:
    tiers, _, top = am.tier_report(tree, files, policy=policy(), head=tree.HEAD)
    return top, {p: t for p, t in tiers.items() if t != "product"}


def test_register_extension_change_is_elevated_and_a_nested_one_is_operator() -> None:
    old = dump(base_register())
    ok = dump(mutated(lambda d: d["rows"][0].update(meta_measured_count=11)))
    assert raised(REGISTER_CHANGE, Tree({REGISTER: old}, {REGISTER: ok})) == ("elevated", {REGISTER: "elevated"})
    nested = dump(mutated(lambda d: d.update(meta_summary={"counts": {"A": 1}})))
    assert raised(REGISTER_CHANGE, Tree({REGISTER: old}, {REGISTER: nested})) == ("operator", {REGISTER: "operator"})


def test_ticket_and_fixture_changes_are_operator_by_path() -> None:
    for files, path in (
        (TICKET_EVIDENCE_CHANGE, "governance/tickets/T-X-1.md"),
        (TICKET_SECTION_CHANGE, "governance/tickets/T-X-2.md"),
        (FIXTURE_CHANGE, "conftest.py"),
    ):
        top, flagged = raised(files, Tree({}, {}))
        assert top == "operator" and flagged[path] == "operator"


def test_the_policy_is_unchanged_in_the_tiers_of_these_paths() -> None:
    assert am.path_tier("intergrax/applications/_shared/security_assembly_resolver.py", policy()) == "elevated"
    assert am.path_tier("tests/unit/docs/test_known_red_classification.py", policy()) == "product"


# --- the read-only tier command -------------------------------------------------------------------------------------


def test_tier_command_marks_content_dependent_paths_and_the_raising_ones() -> None:
    lines: list[str] = []
    code = am.tier_main(["--paths", "docs/a.md", "scripts/hooks/x.py", REGISTER], run=Tree({}, {}), out=lines.append)
    assert code == 0
    assert "operator  scripts/hooks/x.py" in lines and "product   docs/a.md" in lines
    assert f"elevated  {REGISTER}  (content-dependent: an unrecognised change is Operator tier)" in lines
    assert lines[-2] == "overall: operator; raised by: scripts/hooks/x.py"
    assert lines[-1] == "report only: the guard decides at merge"


def test_tier_command_diff_runs_the_content_classifier_on_the_real_content() -> None:
    old = dump(base_register())
    lines: list[str] = []
    assert (
        am.tier_main(
            ["--diff"],
            run=Tree({REGISTER: old}, {REGISTER: dump(mutated(lambda d: d.update(meta_g=1)))}),
            out=lines.append,
        )
        == 0
    )
    assert f"elevated  {REGISTER}  (content recognized as non-weakening)" in lines
    assert lines[-2].startswith("overall: elevated")
    bad = dump(mutated(lambda d: d.update(meta_summary={"a": 1})))
    lines.clear()
    assert am.tier_main(["--diff"], run=Tree({REGISTER: old}, {REGISTER: bad}), out=lines.append) == 0
    assert lines[-2] == f"overall: operator; raised by: {REGISTER}"
    assert "not recognized as non-weakening" in "\n".join(lines)


def test_tier_command_only_reads_and_documents_the_fetch() -> None:
    tree = Tree({}, {})
    am.tier_main(["--paths", "docs/a.md"], run=tree, out=lambda _: None)
    assert {c[1] for c in tree.calls} <= {"fetch", "show"}
    assert "fetches origin/development" in (am.tier_main.__doc__ or "")
    assert "reads the local\n    HEAD" in (am.tier_main.__doc__ or "")


def test_tier_command_needs_input_and_fails_closed_on_a_tool_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        am.tier_main([], run=Tree({}, {}), out=lambda _: None)
    assert am.tier_main(["--paths", "a"], run=lambda cmd: (128, "", "boom"), out=lambda _: None) == am.EXIT_TOOL
    assert "tier" in capsys.readouterr().err
