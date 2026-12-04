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

## Approved

Approved: Operator @ 2026-12-04T12:44:04+01:00 - verbatim: "Tak, wg rekomendacji" ("Yes, per the recommendations."); plan digest `eddd4a78e73a1062d3b6e0aaae19c12e89066ff44c35fceda61815a7f7e15587`; Decision 4 (Operator packet 2, item A5), recorded in `.tmp/session/arch-freeze-orch/OPERATOR_DECISIONS_2026-12-04.md`. Entered by a writer session after the Operator confirmed the entry in that session on 2026-12-04 ("Zatwierdzam, wpisz"); the writer signs nothing.

## Test contract

Plan section 6: one pytest command (AST tests plus WA-13/WA-17) behind the pytest lock, the two maintenance scripts, `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Product paths, `check_intergrax_no_applications_imports.py`, `.github/`, `pyproject.toml`, `uv.lock`, FRZ and roadmap, other PT-G01 gates.

## Lifecycle state

plan_pending — batch S1.4a: plan finalised, digest awaiting the Operator; no work under this digest has started.
