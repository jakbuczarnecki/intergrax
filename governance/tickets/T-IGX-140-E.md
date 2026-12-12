# T-IGX-140-E | II-W1-05 reference workload suite

Mandate: governance/mandates/M-005.yaml
Implementer session: local_0708ea8e-38f1-40a6-b710-4c22011bacb4

## Scope

INTELLIGENCE-X master plan package II-W1-05 (`governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md:642`). Design and seal families REF-II-01..06 (MP:3375, MP:3226-3231) with independent oracles, failure taxonomy, datasets, repeated-trial method and workload profiles, and the four populations and custody contract of MP section 9 (MP:3364). Traceability II-OPR-03, II-OPR-04, II-AC-11, II-OPR-07.

Write set:

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_PROTOCOL.md`
- `testing_support/intelligence_x/__init__.py`
- `testing_support/intelligence_x/workloads/` (task sets as data and code, `oracle.py`, `contamination.py`, `profiles.py`, `manifest.json`, `__main__.py`)
- `tests/qualification/intelligence_x/workloads/`
- `governance/tickets/T-IGX-140-E.md`
- `governance/tickets/plans/PLAN_T-IGX-140-E.md`

## Priority

Execution order in the W1 package (orchestrator decision 2026-12-05; master plan dependencies bind): E (II-W1-05) -> C (II-W1-03) -> B and D (II-W1-02, II-W1-04, minimal) -> F (II-W1-06) -> G (II-W1-07).
Runnable deliverable: runnable reference task sets, oracle, contamination check and load profiles in `testing_support/intelligence_x/workloads/`.

## Plan digest

Plan digest: 9b4b95ff7234f8eae291f0665b2c96f87ade65acb6d055faaf1d7f6dadbc0ed3
Plan: governance/tickets/plans/PLAN_T-IGX-140-E.md

## Approval history

Historical record, superseded by mandate M-005: "Approved - operator @ 2026-12-05T06:06:40Z (Operator chat reply "Zatwierdzam B..G" of 2026-12-05 in the orchestrator session, verified in its transcript by the W1 session and recorded at this time; Plan digest 9b4b95ff7234f8eae291f0665b2c96f87ade65acb6d055faaf1d7f6dadbc0ed3; scope: plan approval only; does not open GATE-II-ENTRY)"

## Status

Execution waits for GATE-II-ENTRY. Ticket and plan preparation only; no package work has been executed and plan
approval is recorded above. Dependencies: II-W1-01 accepted (MP:654). Custody party: the orchestrator session (DEC-10, DEC-18).

## Test contract

See the plan sections "Reproduction commands", "Test contract", "Validator commands" and "Regression scope". Results are recorded as observed. A failure is not fixed.

## Acceptance authority and open Operator decisions

- Package acceptance: the Operator, after independent audit (DEC-22, `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md:333`).
- Sources of other decisions: `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC table).
- Decided (orchestrator, 2026-12-05): sealed wave and final content is stored under `D:/Projekty/_sealed/intergrax/ix-w1/`, outside the repository.
- Decided (orchestrator, 2026-12-05): blind baseline reveal authority is the Operator.
- Decided (orchestrator, 2026-12-05): a protocol revision is signed by recording the SHA-256 manifest digest in the ticket; no new signing infrastructure.
- Decided (orchestrator, 2026-12-05): load-profile numbers, sample rules and SLO/thresholds are not pre-locked at approval; they are set within II-W1-06/II-W1-07 from measured data, and II-W1-05 reports them as not yet set.

## Out of scope

Product code, existing tests, dependencies, environment, gate records, register rows, other W1 package outputs.

## Write set

Taken from PLAN_T-IGX-140-E "Write set".

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_PROTOCOL.md`
- `testing_support/intelligence_x/__init__.py`
- `testing_support/intelligence_x/workloads/`
- `tests/qualification/intelligence_x/workloads/`
- `governance/tickets/T-IGX-140-E.md`
- `governance/tickets/plans/PLAN_T-IGX-140-E.md`

## Review

Pending.

## Lifecycle state

plan_approved

Not executable: W1 execution needs `GATE-II-ENTRY`, which is not open. Mandate M-005 opens no gate.
