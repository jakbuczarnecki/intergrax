# T-IGX-150-A | II-W0-05 prerequisites: P03 long paths and the qdrant extra in CI

Implementer session: local_ab7cef82-48bb-44e6-b4ab-86b0eaad0b05
Mandate: governance/mandates/M-006.yaml
Base: origin/development 33c9ce076

## Scope

Prerequisite for the new II-W0-05 candidate (`T-IGX-079-E`): the EVOL-X P03 git reader enables `core.longpaths`,
and the CI job `gate-governance-tier` installs the `vector-qdrant` extra. Exact write set, tests and acceptance
are in the plan.

## Plan digest

Plan digest: 467c8093e4521bfd57af93bb4e42f480b8d838e942d0ef9573db7962a161e846
Plan: governance/tickets/plans/PLAN_T-IGX-150-A.md

## Test contract

Verification commands 1-3 of the plan.

## Write set

- `testing_support/change_safety/evidence/p03.py`
- `tests/qualification/evol_x/gates/test_evol_x_p03_integrity.py`
- `.github/workflows/unit-tests.yml`
- `tests/unit/runtime/architecture/test_unit_certification_environment_contract.py`
- `scripts/ci/run_regression_gate_ci.py`
- `governance/tickets/T-IGX-150-A.md`

## Out of scope

As listed in the plan; no product tiers, no qualification predicate change, no baseline, no G6.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ ad8b02cec555220604f6b88b12739b4d608952a9
Reviewer session: local_b03ea844-7d62-4df2-9e68-bcaa96916568
Reviewed PR: #1073 merged as a0ab4a8f9392152e328e05f4c4883b13f99df86d

## Open item

A green `full` dispatch run is not observed, so the ticket is not `closed` and no CI evidence is claimed.

- Run 47875892245 on `eb1aa53548eb65f80f556f0886b3707a2fd6a0dd` failed.
- `gate-governance-tier`: dependency sync with `vector-qdrant` and environment conformance passed;
  `Tier boundary and registry audits` stopped at `scripts/maintenance/check_harness_no_getattr.py`, before
  `check_application_production_gates.py`, which therefore did not run.
- The same step failed in run 47858547126 on `ce103ffa5152c0a75f246f440754465c1191e66e`, before the merge.
- Next: after that gate is repaired (outside this ticket), dispatch `unit-tests.yml` with profile `full` again.
