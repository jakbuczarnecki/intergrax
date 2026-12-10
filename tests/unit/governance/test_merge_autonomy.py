# © Artur Czarnecki. All rights reserved.
"""Guarded merge: the register extension allowlist, the tier of global fixtures and tickets, the read-only ``tier``
command. Every rule of the allowlist has a negative case; the cases use neutral names."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from scripts.governance import agent_merge as am
from tests.unit.governance import test_agent_merge_guard as g
from tests.unit.governance.test_bash_guard import _load_guard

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
        d["meta_tags"] = [1, 2]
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


@pytest.mark.parametrize(
    "name",
    [
        "meta_mandatory",
        "meta_verdict_x",
        "meta_gate_count",
        "meta_rule_set",
        "meta_criteria",
        "meta_threshold",
        "meta_limit",
        "meta_budget",
        "meta_enforced",
        "meta_blocked_by",
        "meta_required",
        "meta_proof_run",
    ],
)
def test_added_key_with_a_guard_word_after_the_prefix_is_refused(name: str) -> None:
    assert verdict(mutated(lambda d: d["rows"][0].update({name: 1}))) is not None
    assert verdict(mutated(lambda d: d.update({name: 1}))) is not None


def test_added_key_that_repeats_an_existing_key_of_its_object_is_refused() -> None:
    assert verdict(mutated(lambda d: d["rows"][1].update(meta_evidence_delta_x=1))) is not None
    assert verdict(mutated(lambda d: d["rows"][0].update(meta_my_note=1))) is not None  # contains "note"
    assert verdict(mutated(lambda d: d["rows"][0].update(meta_disposition_copy=1))) is not None
    assert verdict(mutated(lambda d: d.update(meta_schema_copy=1))) is not None  # top level: contains "schema"
    assert verdict(mutated(lambda d: d["rows"][0].update(meta_schema_copy=1))) is None  # not a key of this row
    assert verdict(mutated(lambda d: d["rows"][0].update(meta_id=1))) is None  # shorter than 3: not compared


def test_top_level_additions_are_numbers_only() -> None:
    assert verdict(mutated(lambda d: d.update(meta_a="text"))) is not None
    assert verdict(mutated(lambda d: d.update(meta_a=["x"]))) is not None
    assert verdict(mutated(lambda d: d.update(meta_a=[1, "x"]))) is not None
    assert verdict(mutated(lambda d: d.update(meta_a=[1, 2.5]))) is None
    assert verdict(mutated(lambda d: d["rows"][0].update(meta_a="text"))) is None


def test_an_existing_meta_value_cannot_be_changed_or_removed() -> None:
    old = mutated(lambda d: (d.update(meta_count=1), d["rows"][0].update(meta_label="a")))
    assert verdict(old, old) is None
    assert verdict(mutated(lambda d: (d.update(meta_count=2), d["rows"][0].update(meta_label="a"))), old) is not None
    assert verdict(mutated(lambda d: (d.update(meta_count=1), d["rows"][0].update(meta_label="b"))), old) is not None
    assert verdict(mutated(lambda d: d["rows"][0].update(meta_label="a")), old) is not None  # top-level removed
    assert verdict(mutated(lambda d: d.update(meta_count=1)), old) is not None  # row field removed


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
    clean = mutated(lambda d: d["rows"][0].update(meta_owner="team-a"))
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


# --- Operator-authorized merges (C9) --------------------------------------------------------------------------------

NS = "igx-operator-merge"
SLUG = "o/r"
OPERATOR_FILE = "conftest.py"  # a never-agent-mergeable path: Operator tier, authorizable
SSH_KEYGEN = am.system_tool("ssh-keygen")
if SSH_KEYGEN is None and os.environ.get("CI"):
    raise RuntimeError("the system ssh-keygen is missing: CI must not skip the authorization tests")
needs_ssh = pytest.mark.skipif(SSH_KEYGEN is None, reason="the system ssh-keygen is not installed")


def make_key(folder: Path, name: str) -> Path:
    """A throwaway ed25519 key without passphrase (never a real key); the public key is ``<name>.pub``."""
    path = folder / name
    subprocess.run([str(SSH_KEYGEN), "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(path)], check=True)  # noqa: S603
    return path


def public(key: Path) -> str:
    return " ".join(key.with_name(key.name + ".pub").read_text(encoding="utf-8").split()[:2])


def auth_policy(*keys: Path, age: int = 72, signers: list[str] | None = None) -> str:
    data = yaml.safe_load(POLICY)
    data["operator_authorization"] = {
        "namespace": NS,
        "max_age_hours": age,
        "signers": [public(k) for k in keys] if signers is None else signers,
    }
    return yaml.safe_dump(data)


def sign_record(key: Path, record: Path, namespace: str = NS) -> None:
    subprocess.run(  # noqa: S603
        [str(SSH_KEYGEN), "-Y", "sign", "-n", namespace, "-f", str(key), str(record)], capture_output=True, check=True
    )


def write_record(
    folder: Path,
    key: Path | None,
    *,
    prs: Sequence[tuple[int, str]] = ((42, g.HEAD),),
    repo: str = SLUG,
    base: str = "development",
    age: timedelta = timedelta(0),
    name: str = "r1",
    namespace: str = NS,
    tamper: Callable[[str], str | bytes] | None = None,
) -> Path:
    """Write and sign a record; ``tamper`` rewrites the signed text afterwards (str or raw bytes)."""
    folder.mkdir(parents=True, exist_ok=True)
    text = am.render_authorization(repo, base, datetime.now(UTC) - age, prs)
    record = folder / f"{name}.auth"
    record.write_bytes(text.encode())
    if key is not None:
        sign_record(key, record, namespace)
    if tamper:
        changed = tamper(text)
        record.write_bytes(changed if isinstance(changed, bytes) else changed.encode())
    return record


class AuthRunner(g.FakeRunner):
    """The merge fake plus ``gh repo view``."""

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        if list(cmd)[:3] == ["gh", "repo", "view"]:
            return 0, SLUG + "\n", ""
        return super().__call__(cmd)


def guarded(
    root: Path, monkeypatch: pytest.MonkeyPatch, policy_text: str, pr: dict, **kw: object
) -> tuple[int, AuthRunner, str]:
    monkeypatch.setattr(am, "authorization_root", lambda *a, **k: root)
    runner = AuthRunner(pr)
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = g.run(runner, policy=policy_text, **kw)  # type: ignore[arg-type]
    return code, runner, stdout.getvalue()


def operator_pr(**over: object) -> dict:
    over.setdefault("files", [{"path": OPERATOR_FILE}])
    over.setdefault("body", g.review_body())
    return g.make_pr(**over)


def merged(runner: AuthRunner) -> bool:
    return any(c[:3] == ["gh", "pr", "merge"] for c in runner.calls)


@needs_ssh
def test_a_valid_authorization_lets_the_agent_merge_an_operator_tier_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = make_key(tmp_path, "k")
    write_record(tmp_path / "auth", key)
    code, runner, out = guarded(tmp_path / "auth", monkeypatch, auth_policy(key), operator_pr())
    assert code == 0, runner.err
    assert merged(runner) and "(operator_authorized, tier operator)" in out and "AUTHORIZE" not in out


@needs_ssh
def test_without_a_record_the_pr_is_operator_ready_with_the_authorize_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = make_key(tmp_path, "k")
    code, runner, out = guarded(tmp_path / "auth", monkeypatch, auth_policy(key), operator_pr())
    assert code == am.EXIT_HUMAN and not merged(runner)
    assert "OPERATOR MERGE READY" in out
    assert f"AUTHORIZE: uv run python -m scripts.governance.igx_gov authorize 42@{g.HEAD}" in out


@needs_ssh
@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("unsigned", "unsigned"),
        ("unlisted", "not by a listed signer"),
        ("tampered", "not by a listed signer"),
        ("wrong_namespace", "not by a listed signer"),
        ("wrong_repo", "is for"),
        ("wrong_base", "is for"),
        ("expired", "older than 72 hours"),
        ("future", "in the future"),
    ],
)
def test_an_invalid_authorization_is_exit_3_with_c9(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, reason: str
) -> None:
    key, other = make_key(tmp_path, "k"), make_key(tmp_path, "other")
    root = tmp_path / "auth"
    options: dict[str, object] = {
        "unsigned": {"key": None},
        "unlisted": {"key": other},
        "tampered": {"key": key, "tamper": lambda t: t + f"pr: 43 @ {'c' * 40}\n"},
        "wrong_namespace": {"key": key, "namespace": "other-namespace"},
        "wrong_repo": {"key": key, "repo": "o/other"},
        "wrong_base": {"key": key, "base": "main"},
        "expired": {"key": key, "age": timedelta(hours=100)},
        "future": {"key": key, "age": timedelta(hours=-3)},
    }[case]  # type: ignore[assignment]
    write_record(root, **options)  # type: ignore[arg-type]
    code, runner, _ = guarded(root, monkeypatch, auth_policy(key), operator_pr())
    assert code == am.EXIT_HUMAN and not merged(runner)
    assert "[FAIL] C9:" in runner.err and reason in runner.err


@needs_ssh
@pytest.mark.parametrize("prs", [[(42, "c" * 40)], [(43, g.HEAD)]], ids=["stale_sha", "other_pr"])
def test_a_record_for_another_head_or_pr_is_absent_not_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prs: list[tuple[int, str]]
) -> None:
    key = make_key(tmp_path, "k")
    write_record(tmp_path / "auth", key, prs=prs)
    code, runner, out = guarded(tmp_path / "auth", monkeypatch, auth_policy(key), operator_pr())
    assert code == am.EXIT_HUMAN and not merged(runner) and "AUTHORIZE:" in out


@needs_ssh
def test_authorized_with_a_red_required_check_or_missing_review_is_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = make_key(tmp_path, "k")
    write_record(tmp_path / "auth", key)
    red = operator_pr()
    red["statusCheckRollup"] = g.checks(list(am.load_policy(POLICY).required_checks), "FAILURE")
    code, runner, _ = guarded(tmp_path / "auth", monkeypatch, auth_policy(key), red)
    assert code == am.EXIT_FAIL and "C3" in runner.err and not merged(runner)
    code, runner, _ = guarded(tmp_path / "auth", monkeypatch, auth_policy(key), operator_pr(body="No review."))
    assert code == am.EXIT_FAIL and "C4:" in runner.err and not merged(runner)


@needs_ssh
def test_the_implementer_cannot_merge_an_authorized_pr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = make_key(tmp_path, "k")
    write_record(tmp_path / "auth", key)
    code, runner, _ = guarded(tmp_path / "auth", monkeypatch, auth_policy(key), operator_pr(), session=g.IMPL)
    assert code == am.EXIT_FAIL and am.C5_IMPLEMENTER in runner.err and not merged(runner)


@needs_ssh
@pytest.mark.parametrize(
    "path",
    [
        "governance/merge_policy/protected_paths.yaml",
        "scripts/governance/agent_merge.py",
        "scripts/hooks/igx_bash_guard.py",
        "scripts/governance/igx_gov/cli.py",
    ],
)
def test_a_change_to_the_merge_machinery_is_never_authorizable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    key = make_key(tmp_path, "k")
    write_record(tmp_path / "auth", key)
    pr = operator_pr(files=[{"path": OPERATOR_FILE}, {"path": path}])
    code, runner, out = guarded(tmp_path / "auth", monkeypatch, auth_policy(key), pr)
    assert code == am.EXIT_HUMAN and not merged(runner) and "AUTHORIZE" not in out


@needs_ssh
@pytest.mark.parametrize("signers", [None, []], ids=["no_key", "empty"])
def test_the_feature_is_inert_without_signers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signers: list[str] | None
) -> None:
    key = make_key(tmp_path, "k")
    write_record(tmp_path / "auth", key)
    text = POLICY if signers is None else auth_policy(signers=signers)
    code, runner, out = guarded(tmp_path / "auth", monkeypatch, text, operator_pr())
    assert code == am.EXIT_HUMAN and not merged(runner) and "AUTHORIZE" not in out and "C9" not in runner.err


@needs_ssh
def test_one_record_can_authorize_a_batch_of_prs(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")
    other = "b" * 40
    write_record(tmp_path / "auth", key, prs=[(42, g.HEAD), (43, other)])
    pol = am.load_policy(auth_policy(key))
    runner = AuthRunner(g.make_pr())
    now = datetime.now(UTC)
    root = tmp_path / "auth"
    assert am.authorization_status(runner, pol, 42, g.HEAD, root, now) == ("valid", "")
    assert am.authorization_status(runner, pol, 43, other, root, now) == ("valid", "")
    assert am.authorization_status(runner, pol, 44, other, root, now) == ("absent", "")


def sign_bytes(folder: Path, key: Path, content: bytes, name: str = "shape") -> Path:
    """A correctly signed record whose text has any shape: only the parser can refuse it."""
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / f"{name}.auth"
    record.write_bytes(content)
    sign_record(key, record)
    return record


def valid_text() -> str:
    return am.render_authorization(SLUG, "development", datetime.now(UTC), [(42, g.HEAD)])


def _swap(text: str) -> bytes:
    lines = text.split("\n")
    lines[1], lines[2] = lines[2], lines[1]
    return "\n".join(lines).encode()


def re_issued(text: str, value: str) -> bytes:
    return "\n".join(f"issued: {value}" if ln.startswith("issued: ") else ln for ln in text.split("\n")).encode()


@needs_ssh
@pytest.mark.parametrize(
    "shape",
    [
        lambda t: t.replace("\n", "\r\n").encode(),
        lambda t: t.replace(f"pr: 42 @ {g.HEAD}", f"pr: 42 @ {g.HEAD} ").encode(),
        lambda t: t.replace("base: development\n", "base: development\nrepo: o/other\n").encode(),
        _swap,
        lambda t: (t + "note: hello\n").encode(),
        lambda t: t.replace("v1", "v2").encode(),
        lambda t: t.encode() + b"\xff\xfe\n",
        lambda t: re_issued(t, "2026-13-45T25:61:61Z"),
    ],
    ids=[
        "crlf",
        "trailing_space",
        "duplicate_header",
        "reordered_header",
        "extra_line",
        "bad_schema",
        "non_utf8",
        "date",
    ],
)
def test_a_record_of_any_other_shape_is_never_valid(tmp_path: Path, shape: Callable[[str], bytes]) -> None:
    key = make_key(tmp_path, "k")
    root = tmp_path / "auth"
    sign_bytes(root, key, shape(valid_text()))
    pol = am.load_policy(auth_policy(key))
    state = am.authorization_status(AuthRunner(g.make_pr()), pol, 42, g.HEAD, root, datetime.now(UTC))
    assert state[0] != "valid"


@needs_ssh
def test_an_invalid_record_never_overrides_or_replaces_a_valid_one(tmp_path: Path) -> None:
    """Any valid signed record naming the PR at the head authorizes it; an unsigned or stale one beside it can only
    be ignored, it never grants anything, and alone it is refused."""
    key = make_key(tmp_path, "k")
    root = tmp_path / "auth"
    pol = am.load_policy(auth_policy(key))
    now = datetime.now(UTC)
    write_record(root, None, name="a_unsigned")
    assert am.authorization_status(AuthRunner(g.make_pr()), pol, 42, g.HEAD, root, now)[0] == "invalid"
    write_record(root, key, name="b_valid")
    write_record(root, key, name="c_old", age=timedelta(hours=200))
    assert am.authorization_status(AuthRunner(g.make_pr()), pol, 42, g.HEAD, root, now) == ("valid", "")


@needs_ssh
def test_unusable_ssh_keygen_or_a_changed_signers_file_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = make_key(tmp_path, "k")
    record = write_record(tmp_path / "auth", key)
    pol = am.load_policy(auth_policy(key))
    now = datetime.now(UTC)
    real = am.run_ssh
    for failure in (OSError("gone"), subprocess.TimeoutExpired("ssh-keygen", 30)):

        def broken(*a: object, _f: Exception = failure, **k: object) -> tuple[int, bytes]:
            raise _f

        monkeypatch.setattr(am, "run_ssh", broken)
        assert "not usable" in str(am.authorization_problem(record, pol, 42, g.HEAD, SLUG, now))

    def rewrite(tool: str, args: Sequence[str], **kw: object) -> tuple[int, bytes]:
        allowed = Path(args[args.index("-f") + 1])
        code = real(tool, args, **kw)[0]  # type: ignore[arg-type]
        allowed.write_text("# swapped\n", encoding="utf-8")
        return code, b""

    monkeypatch.setattr(am, "run_ssh", rewrite)
    assert "changed during verification" in str(am.authorization_problem(record, pol, 42, g.HEAD, SLUG, now))


@needs_ssh
def test_only_the_system_ssh_keygen_runs_never_one_planted_in_the_cwd_or_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, other = make_key(tmp_path, "k"), make_key(tmp_path, "other")
    work = tmp_path / "work"
    work.mkdir()
    (work / ("ssh-keygen.exe" if os.name == "nt" else "ssh-keygen")).write_bytes(b"planted")
    monkeypatch.chdir(work)
    monkeypatch.setenv("PATH", str(work) + os.pathsep + os.environ.get("PATH", ""))
    started: list[tuple[str, object]] = []
    real = subprocess.run

    def spy(cmd: Sequence[str], *a: object, **k: object) -> object:
        started.append((cmd[0], k.get("cwd")))
        return real(cmd, *a, **k)  # type: ignore[call-overload]

    monkeypatch.setattr(subprocess, "run", spy)
    forged = write_record(tmp_path / "auth", None, name="forged")
    sign_bytes(tmp_path / "auth", other, forged.read_bytes(), name="forged")  # signed by a key nobody listed
    why = am.authorization_problem(forged, am.load_policy(auth_policy(key)), 42, g.HEAD, SLUG, datetime.now(UTC))
    assert why and "not by a listed signer" in why
    assert started and all(cmd == SSH_KEYGEN for cmd, _ in started)
    assert all(Path(str(cwd)) not in (am.REPO, work) for _, cwd in started)


def test_a_missing_system_tool_is_a_refusal_never_a_path_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(am, "system_tool", lambda name: None)
    with pytest.raises(OSError, match="not found in the system location"):
        am.run_ssh("ssh-keygen", ["-V"])


@needs_ssh
def test_an_authorized_file_exchange_pr_still_needs_the_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = make_key(tmp_path, "k")
    write_record(tmp_path / "auth", key)
    pr = g.make_pr(files=[{"path": "coordination/x_secret/SPEC.md"}], body="No review.")
    code, runner, _ = guarded(tmp_path / "auth", monkeypatch, auth_policy(key), pr)
    assert code == am.EXIT_FAIL and "C4:" in runner.err and not merged(runner)


@pytest.mark.parametrize(
    "path",
    [
        ".claude/settings.json",
        ".claude/settings.local.json",
        ".claude/hooks/x.py",
        ".cursor/hooks.json",
        ".cursor/hooks/x.py",
        "testing_support/checkpoint.py",
    ],
)
def test_more_machinery_paths_are_never_authorizable(path: str) -> None:
    assert am.is_protected(path, am.NON_AUTHORIZABLE)


def test_the_policy_section_is_validated() -> None:
    good = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIexample"
    assert am.load_policy(auth_policy(signers=[good])).auth_signers == (good,)
    assert am.load_policy(POLICY).auth_signers == ()
    for bad in (["not a key"], ["ssh-ed25519"], [5], "x"):
        with pytest.raises(ValueError, match="operator_authorization"):
            am.load_policy(auth_policy(signers=bad))  # type: ignore[arg-type]
    data = yaml.safe_load(POLICY)
    data["operator_authorization"] = {"namespace": NS, "max_age_hours": 0, "signers": []}
    with pytest.raises(ValueError, match="max_age_hours"):
        am.load_policy(yaml.safe_dump(data))
    data["operator_authorization"] = {"namespace": NS, "signers": [good], "extra": 1}
    with pytest.raises(ValueError, match="operator_authorization"):
        am.load_policy(yaml.safe_dump(data))


def fake_ssh(probe: int | None = 1, loaded: str = "") -> Callable[..., tuple[int, bytes]]:
    """The OpenSSH tools of ``authorize``: the passphrase probe answers ``probe`` (None: run it for real), ssh-add -L
    lists ``loaded``; signing runs for real."""

    def ssh(tool: str, args: Sequence[str], *, stdin: bytes | None = None, interactive: bool = False):  # noqa: ANN202
        if tool == "ssh-keygen" and args[0] == "-y" and probe is not None:
            return probe, b""
        if tool == "ssh-add":
            return 0, loaded.encode()
        return am.run_ssh(tool, args, stdin=stdin, interactive=interactive)

    return ssh


def authorize(
    tmp_path: Path, key: Path, specs: list[str], *, policy_text: str | None = None, ssh: object = None,
    pr: dict | None = None,
) -> tuple[int, list[str], str]:  # fmt: skip
    runner = AuthRunner(pr or operator_pr())
    shown: list[str] = []
    stderr = io.StringIO()
    # The fake serves the repository policy; serve the test policy instead.
    served = _serve_policy(runner, policy_text if policy_text is not None else auth_policy(key))
    with contextlib.redirect_stderr(stderr):
        code = am.authorize_main(
            [*specs, "--key", str(key)], run=served, out=shown.append, env={}, root=tmp_path / "auth",
            ssh=ssh or fake_ssh(),
        )  # type: ignore[arg-type]  # fmt: skip
    return code, shown, stderr.getvalue()


def _serve_policy(runner: AuthRunner, text: str) -> Callable[[Sequence[str]], tuple[int, str, str]]:
    def run(cmd: Sequence[str]) -> tuple[int, str, str]:
        if list(cmd)[:2] == ["git", "show"] and str(cmd[2]).endswith(f":{am.POLICY_REL}"):
            return 0, text, ""
        return runner(cmd)

    return run


@needs_ssh
def test_authorize_prints_the_payload_signs_and_the_guard_accepts_it(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")
    code, shown, err = authorize(tmp_path, key, [f"42@{g.HEAD}"])
    assert code == 0, err
    text = "\n".join(shown)
    assert "Demo change" in text and f"operator  {OPERATOR_FILE}" in text
    assert f"{am.AUTH_SCHEMA}\nrepo: {SLUG}\nbase: development\nissued: " in text
    assert f"pr: 42 @ {g.HEAD}" in text
    records = sorted((tmp_path / "auth").glob("*.auth"))
    assert len(records) == 1 and records[0].with_name(records[0].name + ".sig").is_file()
    pol = am.load_policy(auth_policy(key))
    assert am.authorization_status(AuthRunner(g.make_pr()), pol, 42, g.HEAD, tmp_path / "auth", datetime.now(UTC)) == (
        "valid",
        "",
    )


@needs_ssh
def test_authorize_needs_the_full_current_head(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")
    for spec in ("42@bbbbbbbbbbbb", f"42@{g.HEAD[:12]}", f"42@{'b' * 40}"):
        code, _, err = authorize(tmp_path, key, [spec])
        assert code == am.EXIT_FAIL and ("<pr>@" in err or "not bbbb" in err), spec
        assert not (tmp_path / "auth").exists()


@needs_ssh
def test_authorize_refuses_a_key_without_a_passphrase(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")  # no passphrase: the real ssh-keygen probe succeeds
    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], ssh=fake_ssh(probe=None))
    assert code == am.EXIT_FAIL and "no passphrase" in err and not (tmp_path / "auth").exists()


@needs_ssh
def test_authorize_refuses_a_signer_key_loaded_in_an_agent(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")
    loaded = public(key) + " comment\nssh-ed25519 AAAAother x\n"
    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], ssh=fake_ssh(loaded=loaded))
    assert code == am.EXIT_FAIL and "never ssh-add" in err and not (tmp_path / "auth").exists()
    unrelated = "ssh-ed25519 AAAAother x\n"
    assert authorize(tmp_path, key, [f"42@{g.HEAD}"], ssh=fake_ssh(loaded=unrelated))[0] == 0


@needs_ssh
def test_authorize_refuses_without_a_listed_signer_and_for_the_machinery(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")
    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], policy_text=POLICY)
    assert code == am.EXIT_FAIL and "lists no" in err
    pr = operator_pr(files=[{"path": "scripts/hooks/igx_bash_guard.py"}])
    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], pr=pr)
    assert code == am.EXIT_FAIL and "merge machinery" in err and not (tmp_path / "auth").exists()


@needs_ssh
def test_authorize_prints_no_control_characters_of_a_path(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")
    pr = operator_pr(files=[{"path": "conftest.py"}, {"path": "x/\x1b[2Jevil_secret.py"}])
    code, shown, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], pr=pr)
    assert code == 0, err
    assert not any("\x1b" in line for line in shown)


def test_authorize_refuses_a_malformed_argument(tmp_path: Path) -> None:
    code, _, err = authorize(tmp_path, tmp_path / "none", ["42"], policy_text=POLICY)
    assert code == am.EXIT_FAIL and "<pr>@" in err


@needs_ssh
def test_the_payload_is_signed_from_memory_and_the_signature_verifies_against_those_bytes(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")  # no passphrase: the passphrase refusal sits above the signing helper
    policy = am.load_policy(auth_policy(key))
    payload = valid_text().encode()
    signature = am.sign_payload(am.run_ssh, key, policy, payload)
    sig_file = tmp_path / "p.sig"
    sig_file.write_bytes(signature)
    assert am._ssh_verify(payload, sig_file, policy.auth_signers, policy.auth_namespace) is None
    altered = payload + b"pr: 99 @ " + b"c" * 40 + b"\n"
    assert am._ssh_verify(altered, sig_file, policy.auth_signers, policy.auth_namespace) is not None
    assert list(tmp_path.glob("*.auth*")) == []


@needs_ssh
def test_a_signature_of_other_bytes_or_a_failed_signing_leaves_nothing_on_disk(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")

    def other_bytes(tool: str, args: Sequence[str], *, stdin: bytes | None = None, interactive: bool = False):  # noqa: ANN202
        if args[0] == "-Y":
            return am.run_ssh(tool, args, stdin=b"something else", interactive=interactive)
        return fake_ssh()(tool, args, stdin=stdin, interactive=interactive)

    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], ssh=other_bytes)
    assert code != 0 and "does not verify" in err
    assert not list((tmp_path / "auth").glob("*"))

    def failing(tool: str, args: Sequence[str], *, stdin: bytes | None = None, interactive: bool = False):  # noqa: ANN202
        if args[0] == "-Y":
            return 1, b""
        return fake_ssh()(tool, args, stdin=stdin, interactive=interactive)

    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], ssh=failing)
    assert code != 0 and "nothing was recorded" in err and not list((tmp_path / "auth").glob("*"))


@needs_ssh
def test_authorize_refuses_when_a_probe_or_the_agent_client_times_out(tmp_path: Path) -> None:
    key = make_key(tmp_path, "k")

    def slow(tool: str, args: Sequence[str], **kw: object):  # noqa: ANN202
        raise subprocess.TimeoutExpired(tool, 30)

    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], ssh=slow)
    assert code != 0 and not (tmp_path / "auth").exists()

    def slow_agent(tool: str, args: Sequence[str], **kw: object):  # noqa: ANN202
        if tool == "ssh-add":
            raise subprocess.TimeoutExpired(tool, 30)
        return fake_ssh()(tool, args, **kw)  # type: ignore[arg-type]

    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], ssh=slow_agent)
    assert code != 0 and not (tmp_path / "auth").exists()


@needs_ssh
def test_authorize_fails_when_ssh_keygen_is_not_usable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = make_key(tmp_path, "k")
    monkeypatch.setattr(am, "system_tool", lambda name: None)
    code, _, err = authorize(tmp_path, key, [f"42@{g.HEAD}"], ssh=am.run_ssh)
    assert code != 0 and "not found in the system location" in err and not (tmp_path / "auth").exists()


HOOKS = ROOT / "scripts" / "hooks"
SIGNING_COMMANDS = [
    "uv run python -m scripts.governance.igx_gov authorize 42@abcdef123456",
    "python -m scripts.governance.igx_gov authorize 42@abcdef123456 --key k",
    'uv run python -m scripts.governance.igx_gov "authorize" 42@abcdef',
    "ssh-keygen -Y sign -n igx-operator-merge -f ~/.ssh/k record.auth",
    "ssh-keygen -Ysign -n x -f k f",
    "ssh-keygen.exe -f k -Y sign -n x f",
    "echo ok && ssh-keygen -Y sign -n x -f k f",
    "uv run python scripts/governance/igx_gov/__main__.py authorize 42@abcdef",
    "python scripts/governance/igx_gov/cli.py authorize 42@abcdef",
    "FOO=1 uv run python -m scripts.governance.igx_gov authorize 42@abcdef",
    "env X=1 python -m scripts.governance.igx_gov authorize 42@abcdef",
    "uv run --no-sync python -m scripts.governance.igx_gov authorize 42@abcdef",
    "C:/x/.venv/Scripts/python.exe -W ignore -m scripts.governance.igx_gov authorize 42@abcdef",
    'bash -c "python -m scripts.governance.igx_gov authorize 42@abcdef"',
    'cmd /c "python -m scripts.governance.igx_gov authorize 42@abcdef"',
    "echo 'python -m scripts.governance.igx_gov authorize 42@abcdef' | bash",
    "timeout 5 ssh-keygen -Y sign -n x -f k f",
    "env A=1 ssh-keygen -Y sign -n x -f k f",
    "sudo -n ssh-keygen -Y sign -n x -f k f",
    "winpty ssh-keygen -Y sign -n x -f k f",
    "nice ssh-keygen -Y sign -n x -f k f",
    "echo 'ssh-keygen -Y sign -n x -f k f' | sh",
]
HINT = f"AUTHORIZE: uv run python -m scripts.governance.igx_gov authorize 42@{'a' * 40}"
HARMLESS_COMMANDS = ["ssh-keygen -t ed25519 -f k", "ssh-keygen -Y verify -f a -I b -n c -s d", "git status"]
# A mere mention in an argument: the Bash guard parses tokens and allows it; the regex-based Cursor guard blocks it.
MENTION_COMMANDS = [
    f'echo "{HINT} then ssh-keygen -Y sign"',
    f'git commit -m "Docs: {HINT}"',
    f'gh pr create --title t --body "{HINT}"',
]


def _cursor_guard() -> object:
    spec = importlib.util.spec_from_file_location(
        "igx_cursor_guard_under_test", HOOKS / "igx_cursor_integration_guard.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("agent_id", ["", "sub-agent-1"], ids=["session", "sub_agent"])
def test_the_bash_hook_denies_signing_for_every_agent_session(agent_id: str) -> None:
    guard = _load_guard()
    for command in SIGNING_COMMANDS:
        reason = guard.publication_reason(command, "", "", agent_id=agent_id)  # type: ignore[attr-defined]
        # A sub-agent is refused earlier still (it never publishes at all); either way the command is denied.
        assert reason, command  # denied; a stdin-fed shell is denied by the unreadable-text rule instead
        if not agent_id and "| " not in command:
            assert "Operator's own action" in reason, command
    for command in [*HARMLESS_COMMANDS, *MENTION_COMMANDS]:
        assert "Operator's own action" not in guard.publication_reason(command, "", "", agent_id=agent_id)  # type: ignore[attr-defined]


def test_the_bash_hook_keeps_the_raw_barrier_on_the_unparsed_paths() -> None:
    guard = _load_guard()
    assert guard._keyword_fallback("x 'unterminated python -m scripts.governance.igx_gov authorize 42@a") != ""  # type: ignore[attr-defined]
    assert guard._keyword_fallback("x ssh-keygen -Y sign -f k") != ""  # type: ignore[attr-defined]
    assert guard._keyword_fallback("echo harmless") == ""  # type: ignore[attr-defined]


def test_the_cursor_hook_denies_signing() -> None:
    guard = _cursor_guard()
    for command in SIGNING_COMMANDS:
        decision = guard.decide({"command": command, "cwd": str(ROOT)})  # type: ignore[attr-defined]
        assert decision["permission"] == "deny" and "Operator's own action" in decision["user_message"], command
    for command in HARMLESS_COMMANDS:
        decision = guard.decide({"command": command, "cwd": str(ROOT)})  # type: ignore[attr-defined]
        assert "Operator's own action" not in decision.get("user_message", ""), command


def test_tier_command_needs_input_and_fails_closed_on_a_tool_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        am.tier_main([], run=Tree({}, {}), out=lambda _: None)
    assert am.tier_main(["--paths", "a"], run=lambda cmd: (128, "", "boom"), out=lambda _: None) == am.EXIT_TOOL
    assert "tier" in capsys.readouterr().err


# --- testing_support/: elevated with never entries, demoted when a script already uses the unit ----------------------

SUPPORT_NEVER = [
    "testing_support/pytest_*.py",
    "testing_support/checkpoint.py",
    "testing_support/change_safety/*",
    "testing_support/builder.py",
    "testing_support/architecture/*",
    "testing_support/runtime_events.py",
]


def support_policy() -> am.Policy:
    """The repository policy with the testing_support/ entries as proposed (a fixture: the live policy may lag)."""
    data = yaml.safe_load(POLICY)
    data["elevated"] = [*data["elevated"], "testing_support/"]
    data["never_agent_mergeable"] = [*data["never_agent_mergeable"], *SUPPORT_NEVER]
    return am.load_policy(yaml.safe_dump(data))


@pytest.mark.parametrize(
    ("path", "tier"),
    [
        ("testing_support/helpers.py", "elevated"),
        ("testing_support/util/deep/more/x.py", "elevated"),
        ("testing_support/pytest_temp_root.py", "operator"),
        ("testing_support/pytest_anything_new.py", "operator"),
        ("testing_support/checkpoint.py", "operator"),
        ("testing_support/builder.py", "operator"),
        ("testing_support/architecture/a.py", "operator"),
        ("testing_support/architecture/deep/b.py", "operator"),
        ("testing_support/runtime_events.py", "operator"),
        ("testing_support/change_safety/a.py", "operator"),
        ("testing_support/change_safety/nested/deeper/b.py", "operator"),
        ("testing_support/change_safety/data.json", "operator"),
        ("Testing_Support/Change_Safety/Nested/B.py", "operator"),
    ],
)
def test_testing_support_is_elevated_and_the_never_entries_cover_whole_subtrees(path: str, tier: str) -> None:
    assert am.path_tier(path, support_policy()) == tier


class RepoRunner:
    """Origin/development as a dict of files; answers ls-tree, grep, merge-base and show for those files."""

    def __init__(self, repo: dict[str, str], after: dict[str, str] | None = None, grep_code: int = 0) -> None:
        self.repo, self.after, self.grep_code = repo, after or {}, grep_code
        self.greps: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> tuple[int, str, str]:
        cmd = list(cmd)
        if cmd[:2] == ["git", "merge-base"]:
            return 0, "base\n", ""
        if cmd[:3] == ["git", "ls-tree", "-r"]:
            return 0, "\n".join(self.repo) + "\n", ""
        if cmd[:2] == ["git", "show"]:
            rev, path = cmd[2].split(":", 1)
            side = self.after if rev == g.HEAD else self.repo
            return (0, side[path], "") if path in side else (128, "", "missing")
        if cmd[:2] == ["git", "grep"]:
            self.greps.append(cmd)
            if self.grep_code > 1:
                return self.grep_code, "", "boom"
            assert "-i" in cmd  # case-insensitive, as the production call
            needles = [cmd[i + 1] for i, c in enumerate(cmd) if c == "-e"]
            scopes = cmd[cmd.index("--") + 1 :]
            rev = cmd[cmd.index("--") - 1]

            def found(text: str) -> bool:
                if "-E" in cmd:
                    ere = [n.replace("[:space:]", r"\s").replace("[:alnum:]", r"\w") for n in needles]
                    return any(re.search(n, text, re.I | re.M) for n in ere)
                return any(n.lower() in text.lower() for n in needles)

            hits = [
                f"{rev}:{p}"
                for p, text in self.repo.items()
                if any(p == s or p.startswith(s.rstrip("/") + "/") for s in scopes) and found(text)
            ]
            return (0, "\n".join(hits) + "\n", "") if hits else (1, "", "")
        return 125, "", f"unexpected {cmd}"


def support_tier(path: str, repo: dict[str, str], grep_code: int = 0) -> tuple[str, dict[str, str]]:
    runner = RepoRunner(repo, grep_code=grep_code)
    tiers, reasons, _ = am.tier_report(runner, [path], policy=support_policy(), head=g.HEAD)
    return tiers[path], reasons


@pytest.mark.parametrize(
    ("where", "text"),
    [
        ("scripts/run_checks.py", "from testing_support.helpers import go"),
        ("scripts/ci/job.sh", "python testing_support/helpers.py"),
        (".github/workflows/ci.yml", "run: python -m testing_support.helpers"),
        ("pyproject.toml", 'addopts = "-p testing_support.helpers"'),
        ("conftest.py", "pytest_plugins = ['testing_support.helpers']"),
        ("tests/unit/conftest.py", "from testing_support.helpers import go"),
    ],
)
def test_a_testing_support_unit_used_by_repository_scripts_is_operator_tier(where: str, text: str) -> None:
    tier, reasons = support_tier("testing_support/helpers.py", {where: text, "intergrax/x.py": "pass"})
    assert tier == "operator" and where in reasons["testing_support/helpers.py"]


@pytest.mark.parametrize(
    "text",
    [
        "from testing_support import helpers",
        "from TESTING_SUPPORT.Helpers import go",
        "import testing_support",
        "import os, testing_support as ts",
        "from testing_support import (\n    other,\n)",
    ],
)
def test_other_spellings_of_a_reference_make_the_unit_operator_tier(text: str) -> None:
    assert support_tier("testing_support/helpers.py", {"scripts/a.py": text})[0] == "operator"


def test_a_unit_used_only_by_product_tests_and_component_conftests_stays_elevated() -> None:
    repo = {
        "tests/unit/test_x.py": "from testing_support.helpers import go",
        "intergrax/foo/conftest.py": "from testing_support.helpers import go",
        "scripts/other.py": "from testing_support.other import go",
        "pyproject.toml": "[project]",
    }
    assert support_tier("testing_support/helpers.py", repo) == ("elevated", {})


def test_a_nested_file_takes_the_tier_of_its_first_level_unit() -> None:
    repo = {"scripts/run.py": "import testing_support.util"}
    assert support_tier("testing_support/util/deep/x.py", repo)[0] == "operator"
    assert support_tier("testing_support/other/deep/x.py", repo)[0] == "elevated"
    assert support_tier("testing_support/__init__.py", repo)[0] == "operator"


def test_a_failed_reference_search_is_operator_tier() -> None:
    tier, reasons = support_tier("testing_support/helpers.py", {"scripts/a.py": "x"}, grep_code=2)
    assert tier == "operator" and "could not be checked" in reasons["testing_support/helpers.py"]


def test_the_demotion_leaves_the_never_entries_and_other_tiers_alone() -> None:
    runner = RepoRunner({"scripts/a.py": "testing_support.builder"})
    tiers, reasons, top = am.tier_report(
        runner, ["testing_support/builder.py", "intergrax/x.py"], policy=support_policy(), head=g.HEAD
    )
    assert tiers == {"testing_support/builder.py": "operator", "intergrax/x.py": "product"} and reasons == {}
    assert top == "operator" and runner.greps == []


def test_the_skip_rule_covers_testing_support_files() -> None:
    path = "testing_support/helpers.py"

    def verdict(before: str, after: str) -> am.Verdict:
        v = am.Verdict(head=g.HEAD)
        am.check_non_weakening(RepoRunner({path: before}, {path: after}), g.HEAD, [path], support_policy(), v)
        return v

    assert verdict("def f(): ...\n", "def f(): ...\n").errors == []
    added = verdict("def f(): ...\n", "import pytest\n\n@pytest.mark.skip\ndef f(): ...\n")
    assert added.errors and "skip/xfail added" in added.errors[0]
    assert verdict("@pytest.mark.skip\ndef f(): ...\n", "@pytest.mark.skip\ndef f(): ...\n").errors == []
    assert verdict("def f(): ...\n", "def f(): pytest.skip('x')\n").errors != []
    # Fewer assertions are no objection for a helper module (only a test module is held to that).
    assert verdict("def f():\n    assert 1\n", "def f(): ...\n").errors == []
