"""Cursor candidate publication policy: no network or actual remote writes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SHA = "a" * 40
HEAD = "b" * 40


@pytest.fixture
def mod(monkeypatch):
    directory = ROOT / "scripts/cursor"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("cursor_candidate_test", directory / "igx_publish_candidate.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OPERATOR_RECORD = {
    "operator_decision": "Approved: test decision",
    "targets": {"development": "docs", "arch-freeze/rw-train": "product"},
}


@pytest.fixture(autouse=True)
def operator_record(mod, monkeypatch):
    """The trusted Operator record is read from canonical development; tests never hit the network."""
    monkeypatch.setattr(mod, "load_authorization", lambda: OPERATOR_RECORD)


def packet():
    return {
        "schema": 1,
        "wave": "EC-V3-W01",
        "mode": "CHATGPT_DIRECT_IMPLEMENTATION",
        "target": "arch-freeze/rw-train",
        "kind": "product",
        "branch": "ec-v3/w01-vision-fix",
        "base_sha": SHA,
        "ticket": "governance/tickets/T-IGX-043-C.md",
        "write_set": ["intergrax/allowed.py"],
        "pr_title": "fix: candidate publication",
    }


def test_no_review_or_grok_required(mod):
    mod.validate_authorization(packet(), "EC-V3-W01")


def test_schema1_write_set_uses_declared_kind_not_inferred_path_kind(mod):
    product = packet()
    product["write_set"] = ["docs/project/architecture/example.md"]
    with pytest.raises(mod.Blocked, match="authorization kind"):
        mod.validate_authorization(product, product["wave"])
    docs = packet()
    docs["target"] = "development"
    docs["kind"] = "docs"
    docs["write_set"] = ["intergrax/foo.py"]
    with pytest.raises(mod.Blocked, match="authorization kind"):
        mod.validate_authorization(docs, docs["wave"])
    mixed = packet()
    mixed["write_set"] = ["intergrax/foo.py", "docs/project/foo.md"]
    with pytest.raises(mod.Blocked, match="authorization kind"):
        mod.validate_authorization(mixed, mixed["wave"])
    arch_freeze_docs = packet()
    arch_freeze_docs["write_set"] = ["docs/project/foo.md"]
    with pytest.raises(mod.Blocked, match="authorization kind"):
        mod.validate_authorization(arch_freeze_docs, arch_freeze_docs["wave"])


def test_schema1_docs_authorization_accepts_docs_paths(mod):
    p = packet()
    p["target"] = "development"
    p["kind"] = "docs"
    p["write_set"] = ["docs/project/technical/example.md"]
    mod.validate_authorization(p, p["wave"])


def test_schema1_target_must_be_in_operator_record(mod):
    p = packet()
    p["target"] = "some/other-branch"
    with pytest.raises(mod.Blocked, match="target/kind"):
        mod.validate_authorization(p, p["wave"])


@pytest.mark.parametrize(
    "target,kind,path",
    [
        ("arch-freeze/rw-train", "docs", "docs/project/technical/example.md"),
        ("arch-freeze/rw-train", "other", "docs/project/technical/example.md"),
    ],
)
def test_schema1_kind_must_match_operator_record(mod, target, kind, path):
    p = packet()
    p.update(target=target, kind=kind, write_set=[path])
    with pytest.raises(mod.Blocked, match="target/kind"):
        mod.validate_authorization(p, p["wave"])


def test_schema1_missing_operator_record_fails_closed(mod, monkeypatch):
    def missing():
        raise mod.Blocked("integration authorization record missing at canonical development")

    monkeypatch.setattr(mod, "load_authorization", missing)
    p = packet()
    p.update(target="arch-freeze/rw-train", kind="product", write_set=["intergrax/allowed.py"])
    with pytest.raises(mod.Blocked, match="record missing"):
        mod.validate_authorization(p, p["wave"])
    # canonical development needs no record: product and docs are always allowed there
    p.update(target="development", kind="docs", write_set=["docs/project/technical/example.md"])
    mod.validate_authorization(p, p["wave"])


@pytest.mark.parametrize(
    "target,kind,path",
    [
        ("development", "product", "intergrax/allowed.py"),
        ("development", "docs", "docs/project/technical/example.md"),
        ("arch-freeze/rw-train", "product", "intergrax/allowed.py"),
    ],
)
def test_schema1_accepted_target_kind_pairs(mod, target, kind, path):
    p = packet()
    p.update(target=target, kind=kind, write_set=[path])
    mod.validate_authorization(p, p["wave"])


def test_schema1_development_refuses_other_kinds_and_unknown_targets_are_refused(mod):
    for target, kind in (("development", "other"), ("unknown/branch", "product"), ("unknown/branch", "docs")):
        p = packet()
        p.update(target=target, kind=kind)
        with pytest.raises(mod.Blocked, match="target/kind"):
            mod.validate_authorization(p, p["wave"])


def test_existing_wave_records_still_validate(mod, monkeypatch):
    """Schema-level check of every committed wave record (no network): schema, target and kind stay valid."""
    from igx_integrator import parse_authorization

    directory = ROOT / ".cursor" / "publication"
    auth = json.loads((directory / "integration_authorization.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(mod, "load_authorization", lambda: parse_authorization(auth))
    records = sorted(p for p in directory.glob("*.json") if p.name != "integration_authorization.json")
    assert records
    for path in records:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") == 1:
            assert record["mode"] == "CHATGPT_DIRECT_IMPLEMENTATION"
            assert mod.WORKER.fullmatch(record["branch"])
            assert mod._target_allowed(record["target"], record["kind"])
        else:
            assert record.get("schema") == 2
            assert record["target"] == "development"


@pytest.mark.parametrize(
    "field,value",
    [
        ("target", "main"),
        ("branch", "development"),
        ("branch", "ec-v3/../main"),
        ("branch", "ec-v3/x.lock"),
        ("mode", "legacy"),
        ("base_sha", "bad"),
        ("write_set", [".claude/settings.json"]),
        ("write_set", [".cursor/publication/EC-V3-W01.json"]),
        ("write_set", ["scripts/cursor/igx_integrator.py"]),
        ("write_set", ["governance/tickets/T-IGX-043-C.md"]),
    ],
)
def test_denied_authorizations(mod, field, value):
    p = packet()
    p[field] = value
    with pytest.raises(mod.Blocked):
        mod.validate_authorization(p, p["wave"])


def test_diff_scope(mod):
    p = packet()
    mod.assert_scoped({"intergrax/allowed.py"}, p)
    with pytest.raises(mod.Blocked):
        mod.assert_scoped({"intergrax/allowed.py", "intergrax/extra.py"}, p)


def test_target_advancement_checks_ancestry_not_equality(mod, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(mod, "remote_sha", lambda *_: HEAD)
    monkeypatch.setattr(mod, "git", lambda _, *args: calls.append(args) or "")
    mod.verify_target(packet(), tmp_path)
    assert ("merge-base", "--is-ancestor", SHA, HEAD) in calls


def test_publish_creates_only_draft_and_is_idempotent(mod, monkeypatch, tmp_path):
    p = packet()
    calls = []
    drafts = []
    remote = [None]

    def git(_, *args):
        calls.append(args)
        if args[0] == "push":
            remote[0] = HEAD
        return ""

    def command(args, **_):
        calls.append(tuple(args))
        if args[:3] == ["gh", "pr", "create"]:
            drafts.append({"number": 17})
        return ""

    monkeypatch.setattr(mod, "read_authorization", lambda *_a, **_k: p)
    monkeypatch.setattr(mod, "verify_local", lambda *_: HEAD)
    monkeypatch.setattr(mod, "verify_target", lambda *_: None)
    monkeypatch.setattr(mod, "open_prs", lambda _: list(drafts))
    monkeypatch.setattr(mod, "remote_sha", lambda *_: remote[0])
    monkeypatch.setattr(mod, "git", git)
    monkeypatch.setattr(mod, "command", command)
    monkeypatch.setattr(mod, "verify_draft", lambda *_: {"html_url": "https://example.invalid/pr/17"})

    assert mod.publish(p, tmp_path)["result"] == "PUBLISHED_DRAFT"
    assert mod.publish(p, tmp_path)["pr"] == 17
    pushes = [call for call in calls if call[0] == "push"]
    creates = [call for call in calls if call[:3] == ("gh", "pr", "create")]
    assert len(pushes) == 1
    assert pushes[0][-1] == f"{HEAD}:refs/heads/{p['branch']}"
    assert len(creates) == 1 and "--draft" in creates[0]
    assert all("merge" not in call and "--force" not in call for call in calls)


def test_ready_pr_is_refused(mod, monkeypatch):
    p = packet()
    repo = {"full_name": mod.REPO}
    monkeypatch.setattr(
        mod,
        "gh_api",
        lambda _: {
            "state": "open",
            "draft": False,
            "head": {"ref": p["branch"], "repo": repo},
            "base": {"ref": p["target"], "repo": repo},
        },
    )
    with pytest.raises(mod.Blocked, match="draft"):
        mod.verify_draft(p, 17)


def test_authorization_must_come_from_canonical_development(mod, monkeypatch):
    import base64
    import json

    p = packet()
    requested = []

    def api(path):
        requested.append(path)
        return {
            "type": "file",
            "encoding": "base64",
            "content": base64.b64encode(json.dumps(p).encode()).decode(),
        }

    monkeypatch.setattr(mod, "gh_api", api)
    assert mod.read_authorization(p["wave"]) == p
    assert requested == ["contents/.cursor/publication/EC-V3-W01.json?ref=development"]
    monkeypatch.setattr(mod, "gh_api", lambda _: {"type": "file", "encoding": "base64", "content": "!"})
    with pytest.raises(mod.Blocked):
        mod.read_authorization(p["wave"])


@pytest.mark.parametrize("path", ["scripts/Governance/hidden.py", "intergrax/foo.py:stream", "intergrax/dir./x.py"])
def test_windows_alias_paths_are_refused(mod, path):
    p = packet()
    p["write_set"] = [path]
    with pytest.raises(mod.Blocked):
        mod.validate_authorization(p, p["wave"])


def test_draft_wrong_target_or_head_is_refused(mod, monkeypatch):
    p = packet()
    repo = {"full_name": mod.REPO}
    pr = {
        "state": "open",
        "draft": True,
        "head": {"ref": p["branch"], "sha": HEAD, "repo": repo},
        "base": {"ref": "main", "repo": repo},
    }
    monkeypatch.setattr(mod, "gh_api", lambda _: pr)
    with pytest.raises(mod.Blocked, match="draft"):
        mod.verify_draft(p, 17, HEAD)
    pr["base"]["ref"] = p["target"]
    with pytest.raises(mod.Blocked, match="head"):
        mod.verify_draft(p, 17, SHA)


def test_direct_mutations_still_denied():
    path = ROOT / "scripts/hooks/igx_cursor_integration_guard.py"
    spec = importlib.util.spec_from_file_location("cursor_candidate_guard_test", path)
    assert spec and spec.loader
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    assert guard.decide({"command": "git push origin ec-v3/w01-vision-fix"})["permission"] == "allow"
    assert guard.decide({"command": "gh pr create --draft --base arch-freeze/rw-train"})["permission"] == "allow"
    assert guard.decide({"command": "gh pr create --draft --base main"})["permission"] == "deny"
    assert guard.decide({"command": "git push --force origin ec-v3/w01-vision-fix"})["permission"] == "deny"
    assert guard.decide({"command": "gh pr merge 17 --admin"})["permission"] == "deny"
    assert (
        guard.decide({"command": "python scripts/cursor/igx_publish_candidate.py --wave EC-V3-W01"})["permission"]
        == "allow"
    )


def test_preflight_is_read_only_for_fresh_and_existing_candidate(mod, monkeypatch, tmp_path):
    p = packet()
    calls = []
    head = [SHA]
    monkeypatch.setattr(mod, "verify_checkout", lambda *_: head[0])
    monkeypatch.setattr(mod, "verify_local", lambda *_: calls.append("verify_local") or head[0])
    monkeypatch.setattr(mod, "verify_remote_candidate", lambda *_: (None, None))
    monkeypatch.setattr(mod, "command", lambda *_a, **_kw: pytest.fail("unexpected remote mutation"))
    monkeypatch.setattr(mod, "git", lambda *_a: pytest.fail("unexpected git operation"))
    result = mod.preflight(p, tmp_path)
    assert result["result"] == "PREFLIGHT_OK"
    assert result["state"] == "BASE_READY"
    assert calls == []
    head[0] = HEAD
    result = mod.preflight(p, tmp_path)
    assert result["state"] == "CANDIDATE_PRESENT"
    assert calls == ["verify_local"]


def test_preflight_refuses_remote_divergence_before_any_push(mod, monkeypatch, tmp_path):
    p = packet()
    monkeypatch.setattr(mod, "verify_checkout", lambda *_: SHA)
    monkeypatch.setattr(mod, "verify_target", lambda *_: None)
    monkeypatch.setattr(mod, "open_prs", lambda _: [])
    monkeypatch.setattr(mod, "remote_sha", lambda *_: HEAD)
    calls = []

    def git(_, *args):
        calls.append(args)
        if args[0] == "merge-base":
            raise mod.Blocked("remote candidate diverged")
        return ""

    monkeypatch.setattr(mod, "git", git)
    with pytest.raises(mod.Blocked, match="diverged"):
        mod.preflight(p, tmp_path)
    assert [call[0] for call in calls] == ["fetch", "merge-base"]


def test_candidate_requires_exactly_one_ref_per_commit(mod, monkeypatch, tmp_path):
    p = packet()
    monkeypatch.setattr(mod, "verify_checkout", lambda *_: HEAD)
    monkeypatch.setattr(mod, "diff_paths", lambda *_: {"intergrax/allowed.py"})
    message = [f"fix: candidate\n\nRef: {p['ticket']}\n"]

    def git(_, *args):
        if args[0] == "rev-list":
            return HEAD
        if args[2] == "--format=%P":
            return SHA
        if args[2] == "--format=%B":
            return message[0]
        raise AssertionError(args)

    monkeypatch.setattr(mod, "git", git)
    assert mod.verify_local(p, tmp_path) == HEAD
    message[0] += "Ref: governance/tickets/T-IGX-058-A.md\n"
    with pytest.raises(mod.Blocked, match="exactly one"):
        mod.verify_local(p, tmp_path)


def test_cli_preflight_does_not_call_publish(mod, monkeypatch, capsys):
    import sys

    p = packet()
    monkeypatch.setattr(sys, "argv", ["publisher", "--wave", p["wave"], "--preflight"])
    monkeypatch.setattr(mod, "read_authorization", lambda *_a, **_k: p)
    monkeypatch.setattr(mod, "preflight", lambda *_: {"result": "PREFLIGHT_OK"})
    monkeypatch.setattr(mod, "publish", lambda *_: pytest.fail("preflight must not publish"))
    assert mod.main() == 0
    assert '"result": "PREFLIGHT_OK"' in capsys.readouterr().out


def test_live_w01_command_and_preflight_pass_cursor_shell_guard():
    path = ROOT / "scripts/hooks/igx_cursor_integration_guard.py"
    spec = importlib.util.spec_from_file_location("cursor_candidate_live_guard_test", path)
    assert spec and spec.loader
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    command = (
        "Set-Location D:/Projekty/_wt/intergrax/ec-w01; "
        'python "D:/Projekty/intergrax/scripts/cursor/igx_publish_candidate.py" --wave EC-V3-W01'
    )
    assert guard.decide({"command": command})["permission"] == "allow"
    assert guard.decide({"command": command + " --preflight"})["permission"] == "allow"


SCHEMA2_SHA = "c" * 40
SCHEMA2_TREE = "d" * 40
SCHEMA2_TARGET = "e" * 40
SCHEMA2_BLOB = "f" * 40


def schema2_packet():
    return {
        "schema": 2,
        "wave": "AHE-W1",
        "mode": "AUTHORIZED_INTEGRATION",
        "operator_decision": "OD-AHE-08",
        "target": "development",
        "branch": "integrate/ahe-w1-b01-cross-01",
        "pr_number": 815,
        "target_base_sha": SCHEMA2_TARGET,
        "integration_base_sha": SCHEMA2_SHA,
        "integration_base_tree_sha": SCHEMA2_TREE,
        "ticket": "governance/tickets/T-IGX-093-D.md",
        "approved_plan_digest": "2" * 64,
        "write_set": ["applications/adas/new.py"],
        "prior_pr_write_set": ["applications/adas/existing.py"],
        "prior_pr_blob_manifest": {"applications/adas/existing.py": SCHEMA2_BLOB},
    }


def test_schema2_authorization_accepts_integrate_branch(mod):
    mod.validate_authorization(schema2_packet(), "AHE-W1")


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", 1),
        ("mode", "CHATGPT_DIRECT_IMPLEMENTATION"),
        ("target", "arch-freeze/rw-train"),
        ("branch", "ec-v3/x"),
        ("pr_number", 0),
        ("approved_plan_digest", "bad"),
        ("write_set", ["governance/tickets/T-IGX-058-E.md"]),
    ],
)
def test_schema2_denied_authorizations(mod, field, value):
    p = schema2_packet()
    p[field] = value
    with pytest.raises(mod.Blocked):
        mod.validate_authorization(p, p["wave"])


def test_schema2_publish_rejects_no_change_integration_base(mod, monkeypatch, tmp_path):
    p = schema2_packet()
    monkeypatch.setattr(mod, "read_authorization", lambda *_a, **_k: p)
    monkeypatch.setattr(mod, "verify_local", lambda *_: p["integration_base_sha"])
    with pytest.raises(mod.Blocked, match="no implementation candidate"):
        mod.publish(p, tmp_path)


def test_schema2_publish_does_not_create_pr(mod, monkeypatch, tmp_path):
    p = schema2_packet()
    calls = []

    def command(args, **_):
        calls.append(tuple(args))
        return ""

    monkeypatch.setattr(mod, "read_authorization", lambda *_a, **_k: p)
    monkeypatch.setattr(mod, "verify_local", lambda *_: HEAD)
    monkeypatch.setattr(mod, "verify_remote_candidate", lambda *_: (815, SCHEMA2_SHA))
    monkeypatch.setattr(mod, "remote_sha", lambda *_a: HEAD)
    monkeypatch.setattr(mod, "git", lambda *args: "")
    monkeypatch.setattr(mod, "command", command)
    monkeypatch.setattr(
        mod,
        "verify_draft",
        lambda *_a, **_k: {"html_url": "https://example.invalid/pr/815"},
    )
    result = mod.publish(p, tmp_path)
    assert result["result"] == "PUBLISHED_DRAFT"
    assert result["pr"] == 815
    assert not any(call[:3] == ("gh", "pr", "create") for call in calls)


def test_schema2_rejects_unknown_fields(mod):
    p = schema2_packet()
    p["extra"] = True
    with pytest.raises(mod.Blocked, match="unknown schema-2"):
        mod.validate_authorization(p, p["wave"])


def test_ahe_topology_fields_are_validatable(mod):
    p = schema2_packet()
    mod.validate_authorization(p, "AHE-W1")
    required = {
        "schema",
        "mode",
        "wave",
        "operator_decision",
        "target",
        "branch",
        "pr_number",
        "target_base_sha",
        "integration_base_sha",
        "integration_base_tree_sha",
        "ticket",
        "approved_plan_digest",
        "write_set",
        "prior_pr_write_set",
        "prior_pr_blob_manifest",
    }
    assert required.issubset(p.keys())


APPROVED_DIGEST = "2" * 64


def _ticket_with_od(*, decision: str, od_status: str, plan_digest: str, approved_digest: str | None = None) -> str:
    if approved_digest is None:
        approved_digest = plan_digest
    return (
        f"# Ticket\n\nPlan digest: {plan_digest}\n\n"
        "Approved: operator @ 2026-11-28T00:00:00+01:00\n\n"
        "## Lifecycle state\n\nplan_approved\n\n"
        f"## {decision}\n\nStatus: {od_status}\n"
        f"Approved plan digest: {approved_digest}\n"
    )


def test_schema2_ticket_binds_operator_decision_section(mod, monkeypatch, tmp_path):
    p = schema2_packet()
    monkeypatch.setattr(mod, "_plan_digest", lambda _text: APPROVED_DIGEST)

    def gh(path: str, _ref: str) -> str:
        if "PLAN_" in path:
            return "plan\n"
        return _ticket_with_od(decision="OD-AHE-08", od_status="APPROVED", plan_digest=APPROVED_DIGEST)

    monkeypatch.setattr(mod, "gh_file_at_ref", gh)
    mod.verify_ticket_on_development(p, tmp_path, "d" * 40)


def test_schema2_accepts_canonical_od_ahe_08_record(mod):
    """PUB-R02-C: canonical T-IGX-093-D OD-AHE-08 uses ``Status: APPROVED.`` punctuation."""
    ticket = (ROOT / "governance/tickets/T-IGX-093-D.md").read_text(encoding="utf-8")
    mod.verify_operator_decision_binding(ticket, "OD-AHE-08")


def test_schema2_operator_duplicate_status_lines_rejected(mod):
    ticket = (
        "# Ticket\n\n## OD-AHE-08\n\nStatus: APPROVED\nStatus: PENDING\nApproved plan digest: " + APPROVED_DIGEST + "\n"
    )
    with pytest.raises(mod.Blocked, match="contradictory"):
        mod.verify_operator_decision_binding(ticket, "OD-AHE-08")


def test_schema2_prior_pr_topology_historical_anchor_not_development_head(mod, monkeypatch, tmp_path):
    """PUB-R03-C: historical target_base passes; integration tip must not substitute target_base."""
    checkout = tmp_path / "topo"
    checkout.mkdir()
    _init_git(checkout)
    historical = _commit(checkout, {"intergrax/historical.py": "h\n"}, "historical-target")
    integration = _commit(checkout, {"intergrax/integration.py": "i\n"}, "integration-base")
    development_tip = _commit(checkout, {"intergrax/development.py": "d\n"}, "development-tip")
    path = "intergrax/integration.py"
    pkt = schema2_packet()
    pkt["target_base_sha"] = historical
    pkt["integration_base_sha"] = integration
    pkt["integration_base_tree_sha"] = _tree_at(checkout, integration)
    pkt["prior_pr_write_set"] = [path]
    pkt["prior_pr_blob_manifest"] = {path: _blob_at(checkout, integration, path)}
    monkeypatch.setattr(mod, "git", lambda c, *a: _real_git(mod, c, a))
    mod.verify_prior_pr_topology(pkt, checkout)
    pkt_bad = dict(pkt)
    pkt_bad["target_base_sha"] = development_tip
    with pytest.raises(mod.Blocked):
        mod.verify_prior_pr_topology(pkt_bad, checkout)


@pytest.mark.parametrize(
    "decision,status,match",
    [
        ("OD-AHE-07", "APPROVED", "operator decision section missing"),
        ("OD-AHE-08", "PENDING", "contradictory"),
        ("OD-AHE-08", "REJECTED", "contradictory"),
        ("OD-WRONG", "APPROVED", "operator decision section missing"),
    ],
)
def test_schema2_rejects_unbound_operator_decisions(mod, monkeypatch, tmp_path, decision, status, match):
    p = schema2_packet()
    p["operator_decision"] = decision
    monkeypatch.setattr(mod, "_plan_digest", lambda _text: APPROVED_DIGEST)

    def gh(path: str, _ref: str) -> str:
        if "PLAN_" in path:
            return "plan\n"
        return _ticket_with_od(decision="OD-AHE-08", od_status=status, plan_digest=APPROVED_DIGEST)

    monkeypatch.setattr(mod, "gh_file_at_ref", gh)
    with pytest.raises(mod.Blocked, match=match):
        mod.verify_ticket_on_development(p, tmp_path, "d" * 40)


def test_schema2_rejects_substring_operator_mention_without_section(mod, monkeypatch, tmp_path):
    p = schema2_packet()
    monkeypatch.setattr(mod, "_plan_digest", lambda _text: APPROVED_DIGEST)
    ticket = (
        f"# Ticket\n\nPlan digest: {APPROVED_DIGEST}\n\n"
        "Approved: operator @ 2026-11-28T00:00:00+01:00\n\n"
        "## Lifecycle state\n\nplan_approved\n\n"
        "See OD-AHE-08 in commentary; not a registration block.\n"
    )

    def gh(path: str, _ref: str) -> str:
        if "PLAN_" in path:
            return "plan\n"
        return ticket

    monkeypatch.setattr(mod, "gh_file_at_ref", gh)
    with pytest.raises(mod.Blocked, match="operator decision section missing"):
        mod.verify_ticket_on_development(p, tmp_path, "d" * 40)


@pytest.mark.parametrize(
    "auth_digest,ticket_digest",
    [
        (APPROVED_DIGEST, "3" * 64),
        ("4" * 64, APPROVED_DIGEST),
    ],
)
def test_schema2_rejects_ticket_plan_digest_mismatch(mod, monkeypatch, tmp_path, auth_digest, ticket_digest):
    p = schema2_packet()
    p["approved_plan_digest"] = auth_digest
    monkeypatch.setattr(mod, "_plan_digest", lambda _text: APPROVED_DIGEST)

    def gh(path: str, _ref: str) -> str:
        if "PLAN_" in path:
            return "plan\n"
        return _ticket_with_od(
            decision="OD-AHE-08",
            od_status="APPROVED",
            plan_digest=ticket_digest,
            approved_digest=ticket_digest,
        )

    monkeypatch.setattr(mod, "gh_file_at_ref", gh)
    with pytest.raises(mod.Blocked, match="approved plan digest mismatch"):
        mod.verify_ticket_on_development(p, tmp_path, "d" * 40)


def test_schema2_rejects_od_approved_digest_mismatch(mod, monkeypatch, tmp_path):
    p = schema2_packet()
    monkeypatch.setattr(mod, "_plan_digest", lambda _text: APPROVED_DIGEST)

    def gh(path: str, _ref: str) -> str:
        if "PLAN_" in path:
            return "plan\n"
        return _ticket_with_od(
            decision="OD-AHE-08",
            od_status="APPROVED",
            plan_digest=APPROVED_DIGEST,
            approved_digest="5" * 64,
        )

    monkeypatch.setattr(mod, "gh_file_at_ref", gh)
    with pytest.raises(mod.Blocked, match="approved plan digest mismatch"):
        mod.verify_ticket_on_development(p, tmp_path, "d" * 40)


def _init_git(checkout: Path) -> None:
    import subprocess

    for args in (
        ["init"],
        ["config", "user.email", "t@example.invalid"],
        ["config", "user.name", "t"],
    ):
        subprocess.check_call(["git", "-C", str(checkout), *args])


def _commit(checkout: Path, paths: dict[str, str], message: str) -> str:
    import subprocess

    for rel, content in paths.items():
        file_path = checkout / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        subprocess.check_call(["git", "-C", str(checkout), "add", rel])
    subprocess.check_call(["git", "-C", str(checkout), "commit", "-m", message])
    return subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()


def _tree_at(checkout: Path, commit: str) -> str:
    import subprocess

    return subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", f"{commit}^{{tree}}"],
        text=True,
    ).strip()


def _blob_at(checkout: Path, commit: str, path: str) -> str:
    import subprocess

    return subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", f"{commit}:{path}"],
        text=True,
    ).strip()


def _real_git(mod, checkout: Path, args: tuple[str, ...]) -> str:
    import subprocess

    completed = subprocess.run(
        ["git", "-C", str(checkout), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise mod.Blocked(completed.stderr.strip() or completed.stdout.strip() or "git failed")
    return completed.stdout.strip()


def test_schema2_prior_pr_topology_requires_complete_inventory(mod, monkeypatch, tmp_path):
    checkout = tmp_path / "wt"
    checkout.mkdir()
    _init_git(checkout)
    target = _commit(checkout, {"intergrax/target_base.py": "t\n"}, "target")
    integration = _commit(
        checkout,
        {
            "applications/adas/existing.py": "e\n",
            "applications/adas/missing_from_manifest.py": "m\n",
        },
        "prior",
    )

    p = schema2_packet()
    p["target_base_sha"] = target
    p["integration_base_sha"] = integration
    p["integration_base_tree_sha"] = _tree_at(checkout, integration)
    p["prior_pr_write_set"] = ["applications/adas/existing.py"]
    p["prior_pr_blob_manifest"] = {
        "applications/adas/existing.py": _blob_at(checkout, integration, "applications/adas/existing.py"),
    }

    monkeypatch.setattr(mod, "git", lambda c, *a: _real_git(mod, c, a))
    with pytest.raises(mod.Blocked, match="unauthorized prior PR path"):
        mod.verify_prior_pr_topology(p, checkout)


def test_schema2_prior_pr_topology_accepts_exact_inventory(mod, monkeypatch, tmp_path):
    checkout = tmp_path / "wt2"
    checkout.mkdir()
    _init_git(checkout)
    target = _commit(checkout, {"intergrax/target_base.py": "t\n"}, "target")
    path = "applications/adas/existing.py"
    integration = _commit(checkout, {path: "e\n"}, "prior")

    p = schema2_packet()
    p["target_base_sha"] = target
    p["integration_base_sha"] = integration
    p["integration_base_tree_sha"] = _tree_at(checkout, integration)
    p["prior_pr_write_set"] = [path]
    p["prior_pr_blob_manifest"] = {path: _blob_at(checkout, integration, path)}

    monkeypatch.setattr(mod, "git", lambda c, *a: _real_git(mod, c, a))
    mod.verify_prior_pr_topology(p, checkout)


def test_schema2_rejects_incorrect_prior_blob(mod, monkeypatch, tmp_path):
    p = schema2_packet()

    def git(_, *args):
        if args[0] == "rev-parse" and args[1].endswith("^{tree}"):
            return SCHEMA2_TREE
        if args[0] == "rev-parse" and ":" in args[1]:
            return "9" * 40
        return ""

    monkeypatch.setattr(mod, "git", git)
    with pytest.raises(mod.Blocked, match="preserved prior PR blobs"):
        mod.verify_prior_blob_manifest(p, tmp_path)


def test_schema2_rejects_unauthorized_intermediate_commit_path(mod, monkeypatch, tmp_path):
    p = schema2_packet()
    base = SCHEMA2_SHA
    first = "1" * 40
    head = HEAD
    commits = [first, head]

    def git(_, *args):
        if args[0] == "rev-list":
            return "\n".join(commits)
        if args[2] == "--format=%P":
            return base if args[-1] == first else first
        if args[2] == "--format=%B":
            return f"fix\n\nRef: {p['ticket']}\n"
        return ""

    def diff_paths(_checkout, parent, commit):
        if commit == first:
            return {"applications/adas/new.py"}
        if commit == head:
            return {"applications/adas/extra.py"}
        return set()

    monkeypatch.setattr(mod, "verify_checkout", lambda *_: head)
    monkeypatch.setattr(mod, "git", git)
    monkeypatch.setattr(mod, "diff_paths", diff_paths)
    with pytest.raises(mod.Blocked, match="outside exact authorized"):
        mod.verify_local(p, tmp_path)


def test_schema2_remote_divergence_refused(mod, monkeypatch, tmp_path):
    p = schema2_packet()
    monkeypatch.setattr(mod, "verify_checkout", lambda *_: HEAD)
    monkeypatch.setattr(mod, "verify_target", lambda *_: None)
    monkeypatch.setattr(mod, "verify_draft", lambda *_: {})
    monkeypatch.setattr(mod, "open_prs", lambda _: [{"number": 815}])

    def git(_, *args):
        if args[0] == "merge-base":
            raise mod.Blocked("remote candidate diverged")
        return ""

    monkeypatch.setattr(mod, "remote_sha", lambda *_: "9" * 40)
    monkeypatch.setattr(mod, "git", git)
    with pytest.raises(mod.Blocked, match="diverged"):
        mod.verify_remote_candidate(p, tmp_path, HEAD)


def test_schema2_incorrect_pr_number_refused(mod, monkeypatch, tmp_path):
    p = schema2_packet()
    monkeypatch.setattr(mod, "verify_target", lambda *_: None)
    monkeypatch.setattr(mod, "verify_draft", lambda *_: {})
    monkeypatch.setattr(mod, "open_prs", lambda _: [{"number": 999}])
    with pytest.raises(mod.Blocked, match="incorrect PR number"):
        mod.verify_remote_candidate(p, tmp_path, HEAD)
