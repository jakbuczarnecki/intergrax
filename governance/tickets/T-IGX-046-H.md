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

_(awaiting operator)_

## Test contract

Plan section 6: one pytest command (AST tests plus WA-13/WA-17) behind the pytest lock, the two maintenance scripts, `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Product paths, `check_intergrax_no_applications_imports.py`, `.github/`, `pyproject.toml`, `uv.lock`, FRZ and roadmap, other PT-G01 gates.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
