# PLAN T-IGX-154-A - Execution contract final corrective settlement (F01-F07)

Base: `development` @ 369903c01e08829bec531d4d55674b18a4477bc4. Branch: `igx/t-igx-ec-settle`. Source plan:
`agent-env/plans/EXEC_CONTRACT_FINAL_SETTLEMENT_PLAN.md`. Environment layer only: no product path (`intergrax/`,
`agents/`, `applications/`), no roadmap content, no CI or gate weakening, no history rewrite.

## Step-0 facts (at 369903c01)

- F01: `verify_ticket_approvals.py --since origin/main` reproduces locally: 172 checked, 54 failed (same as CI run
  47615902291 of PR #866). Cause: every ticket added on `development` after the old `main` merge-base is "new" in
  that range, so no legacy exception can apply, and the strict grammar (829414e41, 2026-11-16) rejects their
  approval blocks.
- Of the 54: 4 already have a legacy entry on `development` (T-IGX-022-A, 022-B, 023-A, 024-A) and pass once the
  trusted-ref rule below reads the exceptions file from `origin/development`; 4 cite the ticket itself as the
  delegation record (self-delegation: T-IGX-046-H, 051-A, 099-A, 122-B) and get NO entry (they stay failing until
  the Operator re-approves them strictly or ratifies them); the other 46 get one `historical_approval_evidence`
  entry each.
- F02: `agent_merge.py` C7 read a hard-coded roadmap record (`AUTH_RECORD_REL`, AF record).
- F05: the three pins changed by 73835a889 (T-IGX-073-E) point to never-committed content; the files are unchanged
  since and equal the previous pins.
- F06: `expected_red` `stage`/`rung` are only type-checked; the policy comment said "Stage-bound".
- AD04: `git grep` at 369903c01 finds nothing; F03 is stated per ticket in `role_registry.yaml`.

## Changes

1. F01 `scripts/governance/ticket_approval.py`: new legacy kind `historical_approval_evidence` with fields `ticket`
   (one exact ticket path), `kind`, `reason`, `ticket_sha256` (sha256 of the whole LF-normalised ticket text).
   Honoured only by `check_ticket(..., allow_historical=True)` and only when the digest matches; any edit voids it
   and the ticket is then checked strictly. Default `allow_historical=False` keeps every other caller (igx_gov sdd)
   strict. Wildcard/range ticket or missing digest is a load error.
2. F01 `scripts/governance/verify_ticket_approvals.py`: `--since` reads the exceptions file from
   `refs/remotes/origin/development` when it is an ancestor of (or equal to) HEAD, else from the merge-base. An
   entry applies only to a ticket present at the merge-base or at that trusted ref; a ticket added only by the PR
   is never excusable. `--all` reports a historical entry whose digest no longer matches (or whose ticket is gone)
   as a stale error. All three modes pass `allow_historical=True`.
3. F01 `governance/tickets/legacy_approval_exceptions.json`: 46 entries (reason "historical approval evidence, no
   authority" plus the failure class), digests computed by a one-off script from the blobs at 369903c01; purpose
   text updated for the trusted-ref rule. `agent_merge.py` never loads this file (C1 strict, test-pinned).
4. F02 `scripts/governance/agent_merge.py`: `AUTH_RECORD_REL` removed; C7 is `--merge` when the ticket's own
   `operator-delegate` block names a `Delegation:` record under `DELEGATION_RECORD_DIRS`, whose sha is an ancestor
   of `origin/development` and which authorizes the ticket by exact ID (`record_authorizes`); `--squash` otherwise.
   Post-merge parent check unchanged.
5. F06 `scripts/governance/agent_merge.py` docstring of `validate_expected_red` and the `expected_red` comment in
   `governance/merge_policy/protected_paths.yaml`: enforced = check name, exact failing node IDs of the head SHA,
   expiry; stage/rung are type-checked provenance labels only.
6. F03 `governance/agent-control-plane/role_registry.yaml`: one sentence in the implementer description (the
   session a ticket names as Implementer session, parent or delegated, holds the commit right within that ticket's
   approved write set; reviewer/certifier independence unchanged). No `may_commit` change.
7. F05 `docs/project/maintainers/qualification/arch_freeze_program/SOURCES.sha256`: restore the three rows to the
   values before 73835a889 (KNOWN_RED_REGISTER.md d46a5097..., RW_TRAIN_DELEGATION_RECORD.md 9198847c...,
   known_red_register.v1.json 30d940d8...); `sha256sum -c SOURCES.sha256` fully OK.
8. F07: no file change (the Operator writes the decision-register row).

## Write set

- `governance/tickets/T-IGX-154-A.md`
- `governance/tickets/plans/PLAN_T-IGX-154-A.md`
- `scripts/governance/ticket_approval.py`
- `scripts/governance/verify_ticket_approvals.py`
- `governance/tickets/legacy_approval_exceptions.json`
- `scripts/governance/agent_merge.py`
- `governance/merge_policy/protected_paths.yaml`
- `governance/agent-control-plane/role_registry.yaml`
- `governance/TRUSTED_POLICY_PIN.yaml` (re-pin of `role_registry.yaml` after the A4 implementer sentence)
- `tests/unit/governance/test_claude_surface_unchanged.py` (surface pins for the A4 sentence and the policy re-pin)
- `tests/unit/governance/test_agent_merge_guard.py`
- `tests/unit/governance/test_ticket_approval_validator.py`
- `docs/project/maintainers/qualification/arch_freeze_program/SOURCES.sha256`

## Tests

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_ticket_approval_validator.py -q`
  (new: verifier P1 historical entry accepted, P2 dev->main replay with entries on the trusted ref, P3 strict new
  approval unchanged; N1 edited ticket void, N2 ticket absent from the trusted ref, N3 entry only on the PR head,
  N4 `check_ticket` default ignores the entry, N5 wildcard/missing digest load error, N6 `--all` stale entry;
  agent_merge P4 exact-ID delegation record -> `--merge`, N7 personal form -> `--squash`, N8 range-only record
  -> exit 3, N9/N10 static: no `AUTH_RECORD_REL`, no `load_exceptions`/`check_ticket` import).
- `uv run python -m scripts.governance.igx_gov ticket`.
- `uv run python scripts/governance/verify_ticket_approvals.py --since origin/main` (expected: only the 4
  self-delegated tickets fail; this ticket passes as `plan_pending` until the Operator approval line is added).

## Out of scope

Product ARCH-FREEZE work, F04 items, the signed AF record, the decision register row (F07), D-05, GitHub settings,
`.github/` workflows, rewriting the listed tickets, merge.
