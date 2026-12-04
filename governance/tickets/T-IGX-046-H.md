# T-IGX-046-H — PT-G01 G2-only: registry bypass maintenance gate AST (EC-02/P1)

## Scope

ARCH-FREEZE slice of PT-G01 (OD-EC02-P1): AST enforcement of DP-14 in `scripts/maintenance/check_agent_registry_bypass.py` (finding EQOA-A4-004). The rewrite is on `development` (`f364202f0`, `d80ed0875`) without a recorded approval; the remaining work is the non-UTF-8 fail-closed finding (plan sections 1 and 3). Target branch: `development`. Sensitivity: NONPRODUCT.

Write set (post-`plan_approved`):

```text
scripts/maintenance/check_agent_registry_bypass.py
tests/unit/maintenance/test_check_agent_registry_bypass_ast.py
governance/tickets/T-IGX-046-H.md
```

## Plan digest

Plan digest: eddd4a78e73a1062d3b6e0aaae19c12e89066ff44c35fceda61815a7f7e15587

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-046-H.md`](plans/PLAN_T-IGX-046-H.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), operator chat.

Operator decision (English rendering of the Polish answer "Tak, osobna delegacja" to "Will you issue a separate signing
delegation for T-IGX-046-H with digest eddd4a78?", asked after the Operator was told that
`RW_TRAIN_STANDING_DELEGATION_RECORD_2.md` covers only approval commits on `arch-freeze/rw-train` made before FCS):

> Yes, a separate delegation

Plan digest covered: eddd4a78e73a1062d3b6e0aaae19c12e89066ff44c35fceda61815a7f7e15587

Earlier Operator answers in the orchestrator chat on the same day (English renderings): "Yes, only 046-H" and
"Yes, revert and sign". The orchestrator session reports an independent review 4 PASS bound to this digest.

Designated session: a fresh, independent signing session started after the commit that adds this section. Scope:
record the Operator's approval of the exact plan digest above for T-IGX-046-H only, in the `Approved` section of this
ticket, on branch `af-w4-scaffold`, for work that targets `development`. It does not approve the earlier commits
`f364202f0` and `d80ed0875` (plan note on their disposition). It rests on this section, not on record 2. Expires upon
recording this decision. Assurance: `process_enforced`.

Recorded by session: local_59b97559-3862-4910-bb54-f0d39e888f7a (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T13:12:02+01:00
Delegation: governance/tickets/T-IGX-046-H.md@5eaaeb28df84f5fa610e870818311c75b5fe6962
Delegate session: local_f38a67d8-8d6e-4211-b254-09fa525cb2bb
Basis: Operator approval in chat on 2026-12-04 (English rendering "Yes, only 046-H", "Yes, revert and sign", "Yes, a separate delegation"), as recorded in the delegation section above; the orchestrator session reports an independent review 4 PASS bound to this digest (no review record seen by the signing session); work targets `development`; the earlier commits `f364202f0` and `d80ed0875` are not approved by this line.

R-2 attestation supplied by the designated session (local_f38a67d8-8d6e-4211-b254-09fa525cb2bb):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 6: one pytest command (AST tests plus WA-13/WA-17) behind the pytest lock, the two maintenance scripts, `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Product paths, `check_intergrax_no_applications_imports.py`, `.github/`, `pyproject.toml`, `uv.lock`, FRZ and roadmap, other PT-G01 gates.

## Lifecycle state

in_progress

plan_pending → plan_approved (`Approved` section, commit `f87b33103`) → in_progress: batch S1.4a implementation on branch `af-impl-046h`.

Implementer session: local_7780eef2-6c54-497f-a6e2-08901474ecfd

## Verification evidence

Implementer record (plan section 7), not an independent review. Red SHA `719f87c2e`, implementation SHA `3b2853c50`. Logs (local, untracked): `.tmp/proof/T-IGX-046-H/20261204T132411/` in worktree `af-impl-046h`; each log starts with the SHA it ran at. The red log was captured by a re-run in a temporary detached worktree at the red SHA.

| Plan section 6 command | SHA | Result |
|---|---|---|
| 1, red (`cmd1-red-719f87c2e.log`) | `719f87c2e` | 1 failed, 31 passed (`UnicodeDecodeError` escaped the gate), exit 1 |
| 1, green (`cmd1-green-3b2853c50.log`) | `3b2853c50` | 32 passed, exit 0 |
| 2, `check_agent_registry_bypass.py` (`cmd2-3b2853c50.log`) | `3b2853c50` | exit 0 |
| 3, `check_intergrax_no_applications_imports.py` (`cmd3-3b2853c50.log`) | `3b2853c50` | exit 0 |
| 4, `igx_gov ticket` (`cmd4-3b2853c50.log`) | `3b2853c50` | exit 0 |
