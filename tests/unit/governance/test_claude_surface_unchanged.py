# © Artur Czarnecki. All rights reserved.
"""The Cursor software factory must not leak into the Claude Code surface.

Two layers: isolation checks (no factory token in Claude files, Claude Stop hook intact, generated Claude files equal
the committed ones) and pinned git object hashes of the Claude autonomy surface.

Updating a pin: only when the Claude autonomy surface is changed on purpose. Run
`git rev-parse HEAD:<path>` after committing the change, replace the hash below in the same PR and name the change in
that PR's ticket. A pin failing without such a change means a Cursor-side edit leaked into the Claude surface.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CLAUDE = ROOT / ".claude"
FACTORY_TOKENS = ("igx_factory", "igx_factory_stop", "igx_factory_supervisor", "igx_test_lock", "igx-factory.mdc")

# git object ids (blob for a file, tree for a directory) recorded at the factory base c98d9ac0b, verified equal there.
# T-IGX-100-A W1.1 (intentional): intergrax-core.md moved to LF and trimmed to fit the L0 budget. Both pins were
# already stale before W1; deliberate governance edits since the factory base c98d9ac0b, none a Cursor-factory leak:
#  - agent-env/agents (igx-implementer.md): 72ebc39bc, canonical _wt worktree layout wording (T-IGX-058-E), intended.
#  - intergrax-core.md: 4fee5920c (coordination/ search exclusion, EOL churn), 9004a3016 (SDD File Exchange v1.4),
#    72ebc39bc (_wt layout), all intended governance changes.
CLAUDE_SURFACE_PINS = {
    # T-IGX-176-A (intentional): WAITING: stop allowed, Cursor registration docstring fixed, 04f8ecec -> 33e89493.
    # T-IGX-177-A (intentional): early PLAN COMPLETE refused, `- [!]` steps, owner binding, 33e89493 -> e1c97291.
    # T-IGX-177-A (intentional) review: PLAN COMPLETE refused while a `- [!]` step remains, e1c97291 -> 51e802b0.
    # T-IGX-178-A (intentional): no takeover by another session, .git root, autostart, 51e802b0 -> 60bdfeae.
    # T-IGX-178-A (intentional) review: checkout root wins over CLAUDE_PROJECT_DIR, 60bdfeae -> e65c5b02.
    # Activation fix (intentional): autostart on Write/Edit of a mandate plan, e65c5b02 -> 73049a6c.
    # Mandate plan activation (intentional): mandate contract check, ACTIVE/NOT ACTIVE feedback, pending plan,
    # 73049a6c -> 0d91fcd4.
    # T-IGX-012-A (intentional): publication/review/decision autonomy, 0d91fcd4 -> ef8dbe3b.
    # T-IGX-012-A (intentional): task-bounded autonomy, writing never starts a plan, no stop-event owner binding, ef8dbe3b -> 776ff286.  # noqa: E501
    # T-IGX-012-A (intentional): WAITING only without an unblocked step, marker-specific escalation dedup, mark-vector signature, 776ff286 -> 6c94db71.  # noqa: E501
    # T-IGX-012-A (intentional): F10, an owned waiting plan (only `- [!]` left) is not replaced, cleared or taken by another session, 6c94db71 -> 1e06b4c4.  # noqa: E501
    # Delegated publication (intentional): Operator merge is asked only after the guard found it ready.
    # EXEC-CONTRACT-SIMPLIFY (intentional): simplified execution contract.
    # Mandate retirement (intentional): one global execution policy, 897b8d16 -> ad0ec72e.
    # Async wait repair (intentional): `after:` step dependencies hold only on a blocked step, ad0ec72e -> 740a4777.
    # Delivery specifications (intentional): status prints the plan specification, 740a4777 -> ee189830.
    # Agent-env rebuild A (intentional): shadow-only reconcile call with the plan captured before the Stop decision,
    # ee189830 -> 3d2d5c2d.
    # Agent-env rebuild C (intentional): mode on, Stop decided by igx_reconcile, 3d2d5c2d -> ae12548e.
    # Agent-env rebuild C review fix (intentional): Stop decided without the plan pointer, legacy stop on the
    # record, ae12548e -> 639f6cc1.
    # Agent-env rebuild C review fix 2 (intentional): start --resume clears the record stop, 639f6cc1 -> 7a8c15a0.
    # Agent-env rebuild C review fix 3 (intentional): truthful start --resume failure, 7a8c15a0 -> b0ff4ee5.
    # Cursor parity (intentional): goal mode also judges Cursor-native payloads; Claude path unchanged.
    "scripts/hooks/igx_stop_guard.py": "b0ff4ee5dc82dcbecec2ecdd602394ca14e0516f",
    # T-IGX-123-A (intentional): autonomous push of the own branch and PR creation; header comment only.
    # T-IGX-145-A (intentional): may_merge guarded for orchestrator and delivery-closure, 41341475 -> e0b424bc.
    # T-IGX-152-A (intentional): implementer commit right names the ticket Implementer session, e0b424bc -> b888eea2.
    # T-IGX-154-A (intentional): implementer sentence (A4), a9532251 -> d2add09e.
    # T-IGX-170-A (intentional): D-9 delegate/reviewer commit sentence in role_registry.yaml, d2add09e -> 63f77efd.
    # T-IGX-176-A (intentional): role_registry.yaml pytest comment aligned with core, 63f77efd -> 243b8256.
    # T-IGX-177-A (intentional): reviewer may merge mandate tickets; lead may implement them, 243b8256 -> c0b301f7.
    # T-IGX-177-A (intentional) pass 2: package/trace-record skill ids, legacy-only plan approval, c0b301f7 -> 120eb7a6.
    # T-IGX-178-A (intentional): reviewer writes only via review-record, 120eb7a6 -> 8c0ee6eb.
    # T-IGX-178-A (intentional) review: merger wording names the mandate exception, 8c0ee6eb -> ae11f478.
    # T-IGX-012-A (intentional): publication/review/decision autonomy, ae11f478 -> c2437a9a.
    # EE final simplification (intentional): implementer ordinary path, may_merge guarded, c2437a9a -> 864403b8.
    # T-IGX-415-A (intentional): igx-implementer max_parallel 2 -> 6, 864403b8 -> 94e5d96a.
    # EXEC-CONTRACT-SIMPLIFY (intentional): simplified execution contract.
    # Mandate retirement (intentional): one global execution policy, 5b652e74 -> b7e4dc3b.
    # Sub-agent merge denial (intentional): subagent_may_merge and merge_scope in the registry, b7e4dc3b -> 4cad2236.
    # Default-allow publication policy (intentional): the registry header names the Control Plane and the
    # orchestrator merging its executor's PR, 4cad2236 -> c7a2c8fc.
    "governance/agent-control-plane": "c7a2c8fcbbe05d31dd60b65bc3e4184d2100214f",
    # T-IGX-123-A (intentional): role_registry.yaml header comment re-pinned, e8d5614f -> 4284054a.
    # T-IGX-145-A (intentional): role_registry.yaml pin updated for may_merge, 4284054a -> 6a509b97.
    # T-IGX-152-A (intentional): role_registry.yaml re-pinned via --write-pin, 6a509b97 -> 7e06094b.
    # T-IGX-154-A (intentional): role_registry.yaml re-pinned, 9c9ef999 -> f8ca5fad.
    # T-IGX-170-A (intentional): role_registry.yaml re-pinned after the D-9 sentence (A2), f8ca5fad -> 4129a090.
    # T-IGX-176-A (intentional): role_registry.yaml re-pinned via --write-pin, 4129a090 -> 11c69017.
    # T-IGX-177-A (intentional): role_registry.yaml re-pinned via --write-pin, 11c69017 -> 81fd125e.
    # T-IGX-177-A (intentional) pass 2: registries re-pinned via --write-pin, 81fd125e -> a1d31e85.
    # T-IGX-178-A (intentional): registries re-pinned via --write-pin, a1d31e85 -> 38954199.
    # T-IGX-178-A (intentional) review: registries re-pinned via --write-pin, 38954199 -> 0bb4244e.
    # T-IGX-012-A (intentional): publication/review/decision autonomy, 0bb4244e -> 7d57afd4.
    # EE final simplification (intentional): role_registry re-pinned, 7d57afd4 -> 308701f2.
    # T-IGX-415-A (intentional): igx-implementer max_parallel 2 -> 6, 308701f2 -> 776d0a6d.
    # Pre-existing on development: role_registry re-pin (5c87e1ccc) was not mirrored here.
    # EXEC-CONTRACT-SIMPLIFY (intentional): simplified execution contract.
    # Mandate retirement (intentional): one global execution policy, 12ad5beb -> 62fc5db3.
    # Publication policy v2 (intentional): role_registry re-pinned for the default-allow reform, 5a037ec0 -> 73b69445.
    "governance/TRUSTED_POLICY_PIN.yaml": "73b69445c7c6ac68306d01f13d2d1426898c6b1d",
    # T-IGX-152-A (intentional): Cursor stop hook named (igx_sdd_cursor_stop.cmd, loop_limit 5), 133a218a -> f16eba1d.
    # T-IGX-176-A (intentional): ESCALATION:/WAITING:/PLAN COMPLETE pass; Cursor hook text, f16eba1d -> 6f701d0c.
    # T-IGX-177-A (intentional): blocked marker, owner binding, PLAN COMPLETE rule, 6f701d0c -> 307e3a52.
    # T-IGX-177-A (intentional) review: PLAN COMPLETE only when every step is done, 307e3a52 -> 45d70639.
    # T-IGX-178-A (intentional): exit 3, --takeover, autostart, worktree root, 45d70639 -> e7c49592.
    # Activation fix (intentional): model-invocable, plan file starts guard, e7c49592 -> 730a3c09.
    # Mandate plan activation (intentional): ACTIVE / NOT ACTIVE feedback of the written-plan autostart,
    # 730a3c09 -> e34dcfd3.
    # T-IGX-012-A (intentional): task-bounded autonomy, writing never starts a plan, no stop-event owner binding, e34dcfd3 -> 9effcb98.  # noqa: E501
    # T-IGX-012-A (intentional): Stop-hook paragraph for the new WAITING/escalation rules, 9effcb98 -> 03396047.  # noqa: E501
    # Batch Verification (intentional): verify per package, not per edit, c69a7860 -> 6a0018d6.
    # EXEC-CONTRACT-SIMPLIFY (intentional): simplified execution contract.
    # Mandate retirement (intentional): one global execution policy, 56729395 -> 0a0d5899.
    # Delivery specifications (intentional): campaign plans start with the Specification line, 32446185 -> 448de9bd.
    # Agent-env rebuild C (intentional): run-plan is the Operator goal command.
    "agent-env/skills/igx-run-plan": "6c2abcc59b6947f5f17a31e94b1134d8113da73a",
    # T-IGX-123-A (intentional): orchestrator pushes a committed sub-agent branch and opens its PR.
    # T-IGX-145-A (intentional): guarded merge via igx_gov merge, 3b119a41 -> dced25d8.
    # T-IGX-152-A (intentional): correction limit, publication labels, default deny, dced25d8 -> b50eed7f.
    # EXEC-ENV product first (intentional): Proportional orchestration section, 2917eb72 -> 14538805.
    # T-IGX-176-A (intentional): merge conflict example and per-session pytest, 14538805 -> 7346bf47.
    # T-IGX-177-A (intentional): blocked step marked `- [!]`, continue, 7346bf47 -> 481f6b49.
    # T-IGX-178-A (intentional): merge bullet names all implementers and review-record, 481f6b49 -> ac3046ee.
    # Activation fix (intentional): work under a valid mandate, ac3046ee -> dcc59e97.
    # T-IGX-012-A (intentional): publication/review/decision autonomy, dcc59e97 -> d27a4b71.
    # T-IGX-012-A (intentional): headless review-run route in the merge bullet, d27a4b71 -> 69317da9.
    # T-IGX-012-A (intentional): session id written literally in the merge bullet, 69317da9 -> eb96b119.
    # T-IGX-012-A (intentional): task-bounded autonomy, writing never starts a plan, no stop-event owner binding, eb96b119 -> cb1e4cda.  # noqa: E501
    # T-IGX-012-A (intentional): routine vs reserved decisions and resume lifecycle, cb1e4cda -> 14ada513.  # noqa: E501
    # T-IGX-402-A (intentional): ordinary changes need no ticket or review, 14ada513 -> ce223593.
    # EE final simplification (intentional): Ref only on ticket packages, ce223593 -> 052359fb.
    # Delegated publication (intentional): C5 refusal delegates the merge; readiness rule.
    # Batch Verification (intentional): parent does not re-run executor tests, 10c182da -> 3f2cb0d0.
    # EXEC-CONTRACT-SIMPLIFY (intentional): simplified execution contract.
    # Mandate retirement (intentional): one global execution policy, 99f75979 -> 347104b8.
    # Delivery specifications (intentional): orchestrator scope is the delivery specification, 925f2c1f -> fa38482e.
    # Agent-env rebuild C (intentional): autonomy skill rewritten for the goal record, fa38482e -> 784f8107.
    # Agent-env rebuild C (intentional): wake-up recorded by the session through igx_goal wake, 784f8107 -> e753f6aa.
    # Progressive testing (intentional): one test ladder in Verification, e753f6aa -> a81ab508.
    # Review round 2 (intentional): launcher and direct qualification-area policy sentence, a81ab508 -> 280b42d7.
    # Merge autonomy (intentional): tickets and Legacy refs are provenance (bullet in Roles), early `igx_gov tier`
    # check (--paths/--diff) before implementation, separate PRs for independent changes, Operator-tier PR waits only
    # its own item (two-step igx_goal wait + item sequence, grouped request, no repeat at an unchanged head, re-point
    # on a new head), operator-tier table row (Operator, or the agent after a signed authorize), the sentence "Ask
    # for an Operator merge only after OPERATOR MERGE READY for that head" moved into the Operator-wait bullet,
    # grouped Operator-merge message as the general rule, relay of the guard's `AUTHORIZE:` line only when printed
    # (Operator runs `igx_gov authorize <pr>@<sha>` in their own terminal; never composed or run by the agent; no
    # line means a manual Operator merge; the signed authorization is the Operator's merge decision, not a task
    # authorization; re-run merge or publish-run afterwards; expired or invalid `C9:` reported once; chat text is
    # no authorization; a new head voids it), 280b42d7 -> c2f86dff.
    # Four separate permissions (open PR, review, authorization, merge); a refused sub-agent `gh pr create` does not
    # bind the orchestrator, c2f86dff -> daf87da4.
    # Executor liveness (intentional): reconcile requeues an executor without progress and names its worktree, a
    # `DONE:` hand-back is `delivered`, `igx_bounded --stall`, one wake-up while a notice can be lost,
    # daf87da4 -> 00cde52c.
    # Default-allow publication policy (intentional): one publication contract, the orchestrator merges an ordinary
    # sub-agent PR and an elevated one after its review, the Control Plane stays with the Operator,
    # 00cde52c -> ebc56fa4.
    # Engine remediation R3 (intentional): the heavy-run CI channel `igx_gov ci-run` and its `checks
    # ci:<profile>@<sha>` wait named next to the Operator-only broad-run rule (unchanged), ebc56fa4 -> 3cbbf952.
    # #2228 (intentional, Operator-merged): how agents record Operator rulings in registers, 3cbbf952 -> c9cbfa6f.
    # #2233 (intentional, Operator-merged): agents may run one test area directory per pytest run, c9cbfa6f -> f210aa14.
    "agent-env/skills/igx-autonomy": "f210aa1443d16ac35245dfdf4ab9686497d083c8",
    # OD-SDD-MODEL-NEUTRAL-01: intentional shared model-selection rule and native role profile correction.
    # Operator decision 2026-12-04 (intentional): Test budget allows 10 concurrent pytest runs, 2c8d6830 -> 3c8479af.
    # T-IGX-123-A (intentional): push and PR after the gate, merge stays human, 3c8479af -> 2cb2d35a.
    # T-IGX-147-A (intentional): core re-pinned on development, 2cb2d35a -> 07ba3057.
    # T-IGX-145-A (intentional): merge into development only via igx_gov merge, merged with 147-A, 07ba3057 -> 8bed326d.
    # T-IGX-152-A (intentional): commit only as ticket Implementer session; protected paths human, 8bed326d -> ed8ad716.
    # EXEC-ENV product first (intentional): Product first section, 1e8caf4b -> 285ef051.
    # T-IGX-177-A (intentional): plan registration and blocked-step bullet, L0 budget kept, 285ef051 -> 6dfe7321.
    # T-IGX-177-A (intentional) pass 2: mandate authorizes, package delivery skill, 6dfe7321 -> ff5c8fb7.
    # Activation fix (intentional): mandate work, plan file first, history, ff5c8fb7 -> a35a1ec8.
    # T-IGX-012-A (intentional): task-bounded autonomy, writing never starts a plan, no stop-event owner binding, a35a1ec8 -> e76b158b.  # noqa: E501
    # T-IGX-012-A (intentional): Product first names the standing mandate M-000 for an Operator chat task, e76b158b -> d1573a95.  # noqa: E501
    # T-IGX-012-A (intentional): routine technical work and WAITING rule, L0 budget kept, d1573a95 -> d743e166.  # noqa: E501
    # T-IGX-402-A (intentional): ordinary changes need no ticket or review, d743e166 -> 9c21a11a.
    # EE final simplification (intentional): canonical Delivery section, L0 within budget, 9c21a11a -> c89ae14e.
    # Delegated publication (intentional): ask for an Operator merge only after the guard found it ready.
    # Batch Verification (intentional): Test budget gains the Batch Verification line, 0c60cd24 -> 7b43054e.
    # EXEC-CONTRACT-SIMPLIFY (intentional): simplified execution contract.
    # Mandate retirement (intentional): one global execution policy, 37179ec1 -> 25120e8f.
    # Delivery specifications (intentional): canonical delivery-specification rule, aa01be2a -> 42766967.
    # Agent-env rebuild C (intentional): core without ticket vocabulary, step order and handoff, 42766967 -> 9ddc66bc.
    # Agent-env rebuild C leg 2 (intentional): goal wording in core, 9ddc66bc -> 5cf030a6.
    # Agent-env rebuild C fix round 1 (intentional): goal closing sentence, 5cf030a6 -> 49a6f823.
    # Progressive testing (intentional): Test budget: minimal sufficient set, 49a6f823 -> 7f8787a0.
    # Always-on budget fix (intentional): shorter Test budget rule, 7f8787a0 -> 48c3fe7b.
    # Merge autonomy (intentional): Delivery bullet says no ticket or further authorization artifact exists or is
    # needed and old tickets are reference only; wording compressed (Delivery order phrase, Test budget, Session
    # artifacts, Autonomy "advance"; the "Verification" pointer after /igx-autonomy in the Test budget line
    # dropped) to keep the always-on budget, no rule dropped, 48c3fe7b -> 292c1db4.
    # #2233 (intentional, Operator-merged): one test area directory per pytest run, 292c1db4 -> bd079a73.
    # Plain hyphen (intentional, Operator order): section forbidding the em dash, bd079a73 -> 28245271.
    "agent-env/rules/intergrax-core.md": "2824527117bd5a37b36b2c717ee24e13d64634ae",
    # T-IGX-123-A (intentional): igx-implementer may push its own branch and open the PR.
    # T-IGX-153-A (intentional): subagent maxTurns raised and resume rule added, 6b44e056 -> 093eed61.
    # T-IGX-177-A (intentional) pass 2: implementer works on a package write set, 093eed61 -> e4692d53.
    # T-IGX-178-A (intentional): igx-reviewer advisory, never writes Review: PASS, e4692d53 -> 5a2c1bcb.
    # Operator decision 2026-12-06 (intentional): researcher and reviewer maxTurns 60, 5a2c1bcb -> c2e63eb7.
    # Roadmap neutrality (intentional): sfx-* agent texts made roadmap-neutral, c2e63eb7 -> 88674fd9.
    # T-IGX-402-A (intentional): ordinary changes need no ticket or review, 88674fd9 -> 158e1990.
    # EXEC-CONTRACT-SIMPLIFY (intentional): simplified execution contract.
    # Mandate retirement (intentional): one global execution policy, fc134c35 -> d8efa937.
    # Agent-env rebuild C (intentional): native skills preload, d8efa937 -> 787adfc2.
    # Progressive testing (intentional): implementer and reviewer test scope lines, 787adfc2 -> b6a6ed49.
    # Sub-agent PR text (intentional): implementer writes the PR body with the file tool, b6a6ed49 -> 3355b201.
    # Blocked handling (intentional): implementer hands back `BLOCKED: <class>: <reason>`, 3355b201 -> 11bf9245.
    "agent-env/agents": "11bf92452cdb611e249284a107500b4a64929404",
    # T-IGX-116-A (intentional): 0b9c78236 (PR 835, token economy rollout) changed this blob, 77cac162 -> 83348068.
    # T-IGX-142-A (intentional): CLAUDE_CODE_AUTO_COMPACT_WINDOW restored to 200000, 83348068 -> f11040ae.
    # T-IGX-152-A (intentional): PowerShell guard matcher, merge runner, publication denies, 372de51a -> eeade072.
    # T-IGX-177-A (intentional) pass 2: skill override renamed to igx-devos-trace-record, eeade072 -> c9bab51b.
    # T-IGX-178-A (intentional): PostToolUse ExitPlanMode runs igx_stop_guard.py autostart, c9bab51b -> 07885552.
    # T-IGX-178-A (intentional) review: review-record in missing-guard runner + PS denies, 07885552 -> b3941bc3.
    # Activation fix (intentional): PostToolUse Write|Edit|MultiEdit runs autostart, b3941bc3 -> dcf96503.
    # Operator decision (intentional): routine git/gh/test allows, new denies and asks, dcf96503 -> 20f030a1.
    # Delegated publication (intentional): allow igx_gov publish-run.
    # Worktree lifecycle (intentional): reclaim hooks and worktrees allow, 046f1d10 -> 55218ad8.
    # EXEC-CONTRACT-SIMPLIFY (intentional): simplified execution contract.
    # A4 (intentional): one hook process per shell call and per Read; hints folded into the guards.
    # Agent-env rebuild A (intentional): `igx_goal resume` asks like the stop guard `--takeover`, 05d685e5 -> 1a3a2d84.
    # Agent-env rebuild C (intentional): mode on, hook registrations 12 to 6, 1a3a2d84 -> 74eb150d.
    # #2230 (intentional, Operator-merged): Claude Code agents run with UV_LOCKED=1, 74eb150d -> 23d6a398.
    ".claude/settings.json": "23d6a3984ba1f4fadcb3ae5583a940bcd00051fb",
}


def _norm(text: str) -> str:
    return text.replace("\r\n", "\n")


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)  # noqa: S603, S607


def _load_sync():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location("sync_agent_env_iso", ROOT / "scripts/governance/sync_agent_env.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_claude_settings_do_not_reference_factory_scripts() -> None:
    text = (CLAUDE / "settings.json").read_text(encoding="utf-8")
    for token in FACTORY_TOKENS[:4]:
        assert token not in text


def test_no_claude_file_mentions_the_factory() -> None:
    skip_dirs = frozenset({"worktrees", "pytest-cache", ".pytest_cache"})
    files = [
        p for p in CLAUDE.rglob("*") if p.is_file() and not skip_dirs.intersection(p.relative_to(CLAUDE).parts)
    ] + [ROOT / "CLAUDE.md"]
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in ("igx-factory.mdc", "igx_factory"):
            assert token not in text, f"{path.relative_to(ROOT)} mentions {token}"


def test_claude_stop_hook_is_still_the_stop_guard() -> None:
    settings = json.loads((CLAUDE / "settings.json").read_text(encoding="utf-8"))
    commands = [hook["command"] for group in settings["hooks"]["Stop"] for hook in group["hooks"]]
    assert any("igx_stop_guard.py" in command for command in commands)
    assert not any("factory" in command for command in commands)


def test_generated_claude_targets_equal_committed_files() -> None:
    expected = _load_sync().expected_files()
    claude_targets = {path: text for path, text in expected.items() if CLAUDE in path.parents}
    assert claude_targets
    for path, text in claude_targets.items():
        assert path.is_file(), f"missing {path.relative_to(ROOT)}"
        assert _norm(path.read_text(encoding="utf-8")) == _norm(text), path.relative_to(ROOT)


def test_cursor_stop_hook_is_not_the_claude_guard() -> None:
    hooks = json.loads((ROOT / ".cursor" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
    (stop,) = hooks.get("stop", [])
    assert stop["command"] == "scripts/hooks/igx_cursor_stop_dispatch.cmd"
    assert "igx_stop_guard.py" not in stop["command"]
    assert "beforeShellExecution" in hooks


def test_claude_autonomy_surface_matches_pinned_git_hashes() -> None:
    if _git("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
        pytest.skip("not a git checkout")
    for path, pin in CLAUDE_SURFACE_PINS.items():
        committed = _git("rev-parse", f"HEAD:{path}")
        assert committed.returncode == 0, f"{path} is missing from HEAD: {committed.stderr.strip()}"
        assert committed.stdout.strip() == pin, f"{path} differs from its pin (see the update procedure in the header)"
        dirty = _git("status", "--porcelain", "--", path).stdout.strip()
        assert not dirty, f"{path} has uncommitted changes: {dirty}"


def test_pins_cover_every_claude_autonomy_entry_point() -> None:
    assert "scripts/hooks/igx_stop_guard.py" in CLAUDE_SURFACE_PINS
    assert any(path.startswith("governance/agent-control-plane") for path in CLAUDE_SURFACE_PINS)
    assert ".claude/settings.json" in CLAUDE_SURFACE_PINS
    assert all(len(pin) == 40 for pin in CLAUDE_SURFACE_PINS.values())


# --- T-IGX-152-A grep assertions (AT-A02, AT-A18(a)) and guard/merge self-check parity ---


def _read(rel: str) -> str:
    return _norm((ROOT / rel).read_text(encoding="utf-8"))


def test_at_a02_commit_right_names_implementer_session() -> None:
    import yaml

    roles = yaml.safe_load(_read("governance/agent-control-plane/role_registry.yaml"))["roles"]
    assert roles["implementer"]["may_commit"] is True
    assert "Implementer session" in roles["implementer"]["description"]
    assert roles["orchestrator"]["may_commit"] is False
    # The session delivering its own change acts as implementer; no ticket or Ref exists.
    core = _read("agent-env/rules/intergrax-core.md")
    assert "which a session delivering its own change acts as: own branch" in core


def test_at_a18a_run_plan_cursor_stop_hook_matches_cursor_hooks() -> None:
    skill = _read("agent-env/skills/igx-run-plan/SKILL.md")
    assert "igx_cursor_stop_dispatch.cmd" in skill and "loop_limit: null" in skill
    stop = json.loads(_read(".cursor/hooks.json"))["hooks"]["stop"]
    assert stop == [{"command": "scripts/hooks/igx_cursor_stop_dispatch.cmd", "loop_limit": None}]


def test_at_a18a_policy_hierarchy_has_source_classes() -> None:
    text = _read("governance/POLICY-HIERARCHY.md")
    section = text.split("## Policy source classes", 1)[1]
    for name in ("**Product:**", "**Authorization:**", "**Procedure:**"):
        assert name in section
    assert "never widen" in section


def test_merge_self_check_lists_are_equal_in_guard_and_agent_merge() -> None:
    from scripts.governance import agent_merge

    spec = importlib.util.spec_from_file_location("igx_bash_guard_iso", ROOT / "scripts/hooks/igx_bash_guard.py")
    assert spec and spec.loader
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    assert tuple(guard.SELF_CHECK_FILES) == tuple(agent_merge.SELF_CHECK_FILES)
    assert guard.SELF_CHECK_DIR == agent_merge.SELF_CHECK_DIR
    assert guard.BASE_REF == agent_merge.BASE_REF
