# T-IGX-340-A | EC-05/07: wire qualified host authority into the strict GCA injection tests

Mandate: governance/mandates/M-003.yaml
Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c

## Scope

Repair four AC3 tests (R09) failing with `strict host injection requires qualified application environment or
settings`. Stale test wiring, not a product defect: `5c2206635` (T-IGX-097-B) made the factory wrapper require a
qualified environment (or settings), TOOL admission and an immutable policy bundle, and `457210625` added the
authorization boundary. The production caller (`host/factory.py`) supplies all of them; the tests were not
updated. No product code changes.

Negative tests now supply the full authority and match `got EchoAgent`, so they reach the agent type check they
protect. One added test pins the fail-closed refusal without environment and settings.

## Test contract

- `uv run pytest tests/qualification/prod_q/test_prod_q_r1_r7_q_strict_external_work_roster_projection_materialization_gate.py tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_r3_ac3_provenance_and_capabilities.py -q`

## Write set

- `governance/tickets/T-IGX-340-A.md`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_strict_external_work_roster_projection_materialization_gate.py`
- `tests/unit/applications/governed_contractor/strict_host_authority_test_support.py`
- `tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_r3_ac3_provenance_and_capabilities.py`

## Lifecycle state

quality_gate

## Review

Review: PASS @ 3788555ffbb0cd4eaa1e217336d13cdc359f3ce6
Reviewer session: cli_8bccc5fd-e3b8-4889-951f-a760cc193ea2
