# Execution contract - final corrective settlement (F01-F07)

Status: plan (architect). Baseline: `origin/development` = `369903c01e08829bec531d4d55674b18a4477bc4`.
Goal: one shared execution environment that serves every roadmap without being edited per roadmap. No product
ARCH-FREEZE work, no new registry, subsystem or orchestrator, no history rewrite, no CI or gate weakening.

Read basis (honest limit): the main checkout is NOT at the baseline (`refs/heads/development` = `dc572b147`;
only `refs/remotes/origin/development` = `369903c01`). Code was read in the main checkout (`ticket_approval.py`,
`verify_ticket_approvals.py`, tickets) and in worktree `_wt/intergrax/t-igx-152-exec-contract` (`agent_merge.py`,
`protected_paths.yaml`, `role_registry.yaml`, `SOURCES.sha256`). `AF_EXECUTION_AUTHORIZATION_RECORD.md`,
`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` and AD04 were not present in any readable tree. Every such point is
marked **VERIFY** with the exact command. Step 0 of execution runs all VERIFY commands at `369903c01`.

## Findings

| ID | Verdict | Basis | Fix |
|----|---------|-------|-----|
| F01 | FAIL (pre-existing, not caused by #943) | Strict grammar since `829414e41` (2026-11-16). In `--since origin/main` the merge-base is the old `main`; every ticket added on `development` since is "new" (`allow_exceptions=before is not None` is False) and exceptions come from old `main`, so no exception can apply. 54 tickets: 6 approved before 829414e41 (019-A, 022-A/B, 023-A/B, 024-A: free-text or `sha256:` / `.tmp` delegations); the other 48 were approved after it with non-conforming lines (e.g. 140-A/141-A text after the timestamp, 096-A/123-A prose, 073-F "Package B mandate", 075-A Windows path delegation, 099-A self-delegation, 097-B three lines), i.e. merged while `ticket-governance` was not a required check on `development`. 4 "no Lifecycle section" are decorated state values (043-F `` `draft` ``, 051-A/051-N/073-E trailing prose). Only 073-A..D and 073-F are `closed`; the rest are plan_approved / in_progress / quality_gate / ready_for_audit | Evidence/authority split (below) |
| F02 | FAIL (neutrality) | `agent_merge.py:83` `AUTH_RECORD_REL` = AF record; C7 `merge_method` (l.797-802) reads it at `origin/development` | C7 derived from the ticket's own validated Delegation record |
| F03 | PARTIAL | AD04 text not found (VERIFY). `role_registry.yaml` implementer: commit right "holds only for the session the ticket names as Implementer session" - per ticket, not per role; C4/C5 already forbid that session to review or merge. Not stated that a parent (orchestrator) session may be that session; core rule reads "orchestrator: none" | One sentence in `role_registry.yaml` implementer description; no `may_commit` change |
| F04 | BLOCKED (Operator act) | Signed record must not be extended by agents; contents not readable here (VERIFY) | Classification + one Operator addendum package (below) |
| F05 | BLOCKED (needs git log) | `SOURCES.sha256` pins KNOWN_RED_REGISTER.md `837e7340...`, RW_TRAIN_DELEGATION_RECORD.md `9469281e...`, known_red_register.v1.json `e20a2b26...` (last refresh comments: AF-W2-GATE-BIND-01, T-IGX-078-A). RW_TRAIN_DELEGATION_RECORD.md says it "is never widened in place" | Re-pin only rows whose diverging commit was authorized; else decision item |
| F06 | PARTIAL | `validate_expected_red` checks `stage`/`rung` only for type; `expected_red_reason` decides on check name, exact JUnit node-ID set and `expires`. Stage/rung are NOT enforced. Policy comment says "Stage-bound". Local `required_checks` (9) = the 9 named contexts by job name; live ruleset VERIFY | Correct the wording (stage/rung = provenance labels); do not add a roadmap stage source to a neutral tool |
| F07 | PARTIAL | No validator reads the record status line (grep of `scripts/` in the 152 worktree: none; VERIFY at baseline). Authority already comes from Operator-only merge (`docs/*authorization_record*` is `never_agent_mergeable`) plus sha ancestry in C1 | Operator register row; no code |

### F01 design (evidence vs authority)

1. `ticket_approval.py`: add exception kind `historical_approval_evidence`, fields `ticket`, `kind`, `reason`,
   `ticket_sha256` (sha256 of the whole LF-normalised ticket text at HEAD). Honoured only when
   `check_ticket(..., allow_historical=True)` and the digest matches; any edit of the ticket voids it (the ticket then
   must validate strictly). Covers all 8 failure classes, including the lifecycle-parse ones. Per ticket, no
   wildcard, no range.
2. Only `verify_ticket_approvals.py` passes `allow_historical=True`. `agent_merge.py` never calls `load_exceptions`
   or `check_ticket` (verified: imports only `POST_PLAN_STATES, implementer_session, parse_approval_block,
   parse_state, record_names_ticket`; C1 is strict and fails closed). `igx_gov/sdd.py` (l.312, l.1750) uses
   `check_ticket` with exceptions: default `allow_historical=False` keeps it strict. Test pins both.
3. Trusted exceptions source in `--since` mode: the file at `refs/remotes/origin/development` when that ref is an
   ancestor of (or equal to) HEAD, else the merge-base (unchanged). Exceptions may apply to a ticket absent at the
   merge-base only if the ticket exists at that trusted ref. A feature PR into `development` still cannot excuse
   itself (its new ticket is not on `origin/development`; the exceptions file is default-deny = Operator merge).
4. New approvals stay strict: tickets not on `origin/development` never get exceptions; C1 never honours them.
5. What passes when: nothing changes for #866 until the settlement PR is Operator-merged into `development`. Then
   #866's head (= `development` tip) contains the entries and the code; a rerun of `ticket-governance` on #866
   passes for every entry whose digest still matches. Any ticket edited later voids its entry and fails again
   (correct: it must be re-approved strictly). VERIFY that the job fetches `origin/development` (fetch-depth 0):
   `git show 369903c01:.github/workflows/ticket-governance.yml | grep -n -E "fetch-depth|BASE_REF|verify_ticket_approvals"`.
6. Authority consequence (explicit): the 49 non-closed tickets keep no agent-merge authority from these entries.
   Continuing any of them through `igx_gov merge` needs a conforming approval block (Operator personal line or a
   valid delegation record). Listed in the package as information, not as a new grant.

### F02 design

`merge_method`: `merge` when the ticket's approval is `operator-delegate` and C1's `check_delegation` accepted its
`Delegation:` record by exact ID (`record_authorizes`, record under `DELEGATION_RECORD_DIRS`, sha ancestor of
`origin/development`); else `squash`. Remove `AUTH_RECORD_REL`. Same grammar, same post-merge parent check, no new
policy key, no per-roadmap edit. VERIFY that the AF tickets point their `Delegation:` at the AF record and list
personal-form tickets the record names (these would switch to squash; escalation trigger, Operator merges them with
a merge commit):
`git grep -n "^Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md@" 369903c01 -- governance/tickets/`

### F04 classification (provisional; VERIFY against the record text)

`git show 369903c01:docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md | grep -n -E "PT-Q13|PT-V0[2356]|T-AF2-|T-B8-|KR-(07|23|27)|115-A"`

| Item | Class | Owner ticket / scope / deps |
|------|-------|-----------------------------|
| T-AF2-CI-HEAD-RUN, T-AF2-CLOSED-WORLD remainder, T-AF2-EXPECTED-RED-PROBE, T-AF2-TYP-MEASURE | routine | one new ticket each (plan_pending, scaffolded by orchestrator); scope = item text in record; no deps beyond CI head run first |
| T-AF2-VALIDATOR-HARDEN | routine, protected paths | own ticket; Operator merge (scripts/governance protected) |
| PT-Q13, PT-V02, PT-V03, PT-V05, PT-V06 | routine execution, settled by an independent session | own tickets; V-nodes after the evidence they verify |
| KR-07, KR-23, KR-27 | routine if FIX; material if ENV->OUT or class change (OUT needs cited Operator decision, KNOWN_RED_REGISTER rule 3) | own ticket per row |
| T-AF2-BND-CLOSURE, T-AF2-REQUAL-HIST-PASS | material (closure / acceptance of historical evidence) | Operator decision |
| T-B8-ECAP-16, T-B8-ROADMAP | material (ECAP revision, roadmap) | Operator decision |
| T-IGX-115-A | VERIFY: `git show 369903c01:governance/tickets/T-IGX-115-A.md \| grep -n -E "^Approved|Lifecycle" -A2` | routine if approved plan exists |

Ticket scaffolding for F04 is outside this write set (follows the Operator package).

### F05 commands (run by the caller; decide per row)

```
P=docs/project/maintainers/qualification/arch_freeze_program
for f in KNOWN_RED_REGISTER.md RW_TRAIN_DELEGATION_RECORD.md known_red_register.v1.json; do git show 369903c01:$P/$f | sha256sum; done
L=$(git log -1 --format=%H 369903c01 -- $P/SOURCES.sha256)
git log --format='%H %cI %an %s%n%b' $L..369903c01 -- $P/KNOWN_RED_REGISTER.md $P/RW_TRAIN_DELEGATION_RECORD.md $P/known_red_register.v1.json
git log --format='%H %cI %s' -3 369903c01 -- $P/RW_TRAIN_DELEGATION_RECORD.md
git diff <first-diverging-commit>^ 369903c01 -- $P/RW_TRAIN_DELEGATION_RECORD.md
```
Rule: re-pin a row only if the diverging commit carries a `Ref:` ticket whose approval validates strictly and whose
plan `## Write set` lists the file. RW_TRAIN_DELEGATION_RECORD.md: any change of the covered-tickets table is
unauthorized by its own text -> decision item D-05 (revert by a new commit or Operator ratification), no re-pin.

### F01 grammar history (run by the caller, recorded in the ticket)

```
git log --format='%H %cI %s' 829414e41^..369903c01 -- scripts/governance/ticket_approval.py scripts/governance/verify_ticket_approvals.py
for t in $(grep -oE 'T-IGX-[0-9]{3}-[A-Z]' .tmp/session/ec-final-settlement/f01_fails.txt | sort -u); do
  echo "$t $(git log --format='%h %cI' -S'Approved:' --reverse 369903c01 -- governance/tickets/$t.md | head -1)"; done
```

### F03 / F06 / F07 VERIFY

```
git grep -n "AD04" 369903c01 -- agent-env governance docs
git grep -n -E "UNSIGNED|AUTHORIZATION_RECORD" 369903c01 -- scripts .github
gh api repos/{owner}/{repo}/rulesets/26771061 --jq '.rules[]|select(.type=="required_status_checks")|.parameters.required_status_checks[].context'
```
If AD04 requires more than per-ticket implementer binding (e.g. a session acting for several tickets at once), stop
with `ESCALATION: plan/rules contradiction`.

## Write set

- `governance/tickets/T-IGX-<NNN>-A.md` (settlement ticket; number assigned at scaffold)
- `governance/tickets/plans/PLAN_T-IGX-<NNN>-A.md`
- `scripts/governance/ticket_approval.py`
- `scripts/governance/verify_ticket_approvals.py`
- `governance/tickets/legacy_approval_exceptions.json`
- `scripts/governance/agent_merge.py`
- `governance/merge_policy/protected_paths.yaml`
- `governance/agent-control-plane/role_registry.yaml`
- `tests/unit/governance/test_agent_merge_guard.py`
- `tests/unit/governance/test_verify_ticket_approvals.py` (VERIFY name: `git ls-tree --name-only 369903c01 tests/unit/governance/ | grep -i approval`; use the existing file)
- `docs/project/maintainers/qualification/arch_freeze_program/SOURCES.sha256` (only rows authorized per F05 rule)

Operator-authored, not in the agent write set: register row (F07), AF addendum (F04), D-05 resolution.

## Steps

0. Run every VERIFY command at `369903c01`; record outputs in the ticket. Contradiction -> ESCALATION.
1. `ticket_approval.py`: new kind + `allow_historical` (default False).
2. `verify_ticket_approvals.py`: trusted-ref rule (F01.3), pass `allow_historical=True`, `--all` stale check for the
   new kind (digest mismatch or ticket untracked = stale error).
3. `legacy_approval_exceptions.json`: one entry per failing ticket at `369903c01` (`--since origin/main` replay
   locally), reason = "approved <date> under <grammar>; evidence only, no authority", digest computed by a one-off
   command (`.tmp/` only), never hand-typed.
4. `agent_merge.py`: F02 C7, remove `AUTH_RECORD_REL`, docstring F06 wording; `protected_paths.yaml` comment.
5. `role_registry.yaml` implementer description, appended: "Any session, including a parent orchestrator session,
   named as Implementer session of an approved ticket holds this role for that ticket only; it may not review,
   merge, sign or certify that ticket. Role flags (may_commit) are unchanged."
6. `SOURCES.sha256`: authorized re-pins only, each with a `# digest refreshed <date> (T-IGX-<NNN>-A, <commit>)` line.
7. One `uv run pytest` over the two test files; `igx_gov ticket`; reviewer; PR (Operator merge: protected paths).

## Tests (targeted)

`tests/unit/governance/test_verify_ticket_approvals.py`:
- P1 historical entry with matching `ticket_sha256` -> EXCEPTION, exit 0 (one per failure class incl. no lifecycle).
- N1 ticket edited after entry -> FAIL ("void"). N2 entry for a ticket not on `origin/development` in `--since` -> FAIL.
- N3 entry added only on the PR head (not on trusted ref) -> not applied. N4 `check_ticket` default
  (`allow_historical=False`, sdd path) ignores the entry. N5 wildcard / range / missing digest -> load error.
- P2 dev->main simulation: HEAD = origin/development tip with entries, base = older main -> exit 0.
- N6 `--all` stale entry -> FAIL. P3 strict new approval still validates unchanged.

`tests/unit/governance/test_agent_merge_guard.py`:
- P4 delegate ticket whose Delegation record authorizes by exact ID -> `--merge`, parents (base, head).
- N7 personal-form ticket -> `--squash`. N8 record names by range only -> exit 3 (unchanged).
- N9 historical entry present for the ticket, approval non-conforming -> C1 fail (entries never honoured).
- N10 no `AUTH_RECORD_REL` symbol; module has no `load_exceptions` reference (static assert).

## Acceptance criteria

- `verify_ticket_approvals.py --since origin/main` at the settlement head: 0 failed; every excepted line names the
  kind; count of entries = count of failing tickets at step 0, no more.
- `agent_merge.py` C1 result unchanged for every existing test; C7 tests P4/N7 pass; no roadmap path literal left in
  `agent_merge.py` (`grep -n "arch_freeze" scripts/governance/agent_merge.py` empty).
- `role_registry.yaml` `may_commit` values unchanged (diff limited to one description).
- After Operator merge: #866 `ticket-governance` rerun green; recorded run id in the ticket.
- `git symbolic-ref HEAD` succeeds; no history rewrite; merge commit kept.

## Risks and escalation triggers

- Trusted-ref rule widens what a dev->main PR accepts: bounded to Operator-merged, digest-pinned entries.
- Step 0 shows a failing ticket whose approval was forged or self-delegated (099-A cites itself): entry reason
  says so; it gives no authority; Operator may instead require re-approval (package item A2 option).
- AF tickets with personal approvals named in the record (F02 VERIFY non-empty) -> Operator merge with merge commit.
- AD04 wider than per-ticket binding; F05 unauthorized change; ruleset contexts differ -> ESCALATION.

## Operator authorization package (one block)

```
Settlement ticket T-IGX-<NNN>-A, plan digest <sha256>:
Approved: operator @ <ISO8601 with offset>
A1 I approve plan PLAN_T-IGX-<NNN>-A at the digest above (write set as listed; I merge the PR myself, merge commit).
A2 I ratify the <N> per-ticket entries of kind historical_approval_evidence in legacy_approval_exceptions.json at
   the PR head as evidence of past approvals only. They grant no authority for any future action; agent merge
   never honours them.
A3 C7 merge method follows the ticket's own validated delegation record; AUTH_RECORD_REL is removed.
A4 Implementer competence binds to the Implementer session named in an approved ticket, for that ticket only.
A5 SOURCES.sha256 re-pins: <rows authorized at step 0>. D-05: <revert | ratify> for <rows not authorized>.
A6 (register row, ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md, written by me) "AF_EXECUTION_AUTHORIZATION_RECORD.md is
   SIGNED: signature commit 46b164220 over signed text 25dcfbe52. The 'UNSIGNED' status line is pre-signature text
   kept unchanged because the signed text is immutable."
A7 (separate addendum file, signed by me, exact IDs in '## Authorized tickets') routine F04 items after their
   tickets exist; material items (BND-CLOSURE, REQUAL-HIST-PASS, ECAP-16, ROADMAP, KR class changes) decided
   individually.
```
A personal `Approved: operator @ ...` line is required: no delegation record covers protected-path changes.

## Out of scope

Product ARCH-FREEZE work; executing F04 items; editing the signed AF record; GitHub ruleset or settings; new
registries, policy keys or stage sources; changes to `.github/` workflows (unless step 0 shows the fetch is
shallow -> ESCALATION); rewriting the 54 tickets; core rule / adapter regeneration; F08 cost telemetry.
