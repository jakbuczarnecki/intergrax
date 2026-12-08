# T-IGX-372-A — EC-17 W2 item replay and EC probe records

Mandate: governance/mandates/M-003.yaml
Implementer session: local_2f9a9667-c71f-4b3a-8e66-5259632a21cc

## Scope

Preregister one hashed pytest probe per EC-17 W2 item (`EQO-W2-01..13`), run them and the WB01-WB12
probes at a named revision, and record the outcome of each item as evidence or an exact blocker.

## Test contract

`uv run pytest tests/unit/qualification/test_ec_evidence_reuse.py -q`

## Write set

- `governance/tickets/T-IGX-372-A.md`
- `governance/tickets/T-IGX-297-A.md`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec17/EC17_RECORD.md`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec17/RESULTS.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec17/RESULTS_WIDENED.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/wb05/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec17/EC16_EC25_EC18_BLOCKED.md`
- `scripts/qualification/ec_evidence_reuse.py`
- `tests/unit/qualification/test_ec_evidence_reuse.py`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-01/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-02/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-03/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-04/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-05/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-06/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-07/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-08/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-09/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-10/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-11/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-12/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-13/RUN_MANIFEST.json`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec17/`

## Out of scope

Product code changes, A4-040, ARCH-FREEZE-held items, Operator-reserved decisions.

## Lifecycle state

quality_gate

## Review

Pending.

Review: PASS @ 0b692becafa6b2fe704b795ed2d858abe0fb70ac
Reviewer session: cli_3a356554-ef64-4e64-8f65-8212816a9754

Review: PASS @ b17610d4e1a6e0f0697dc259ad0fc345a3b3e990
Reviewer session: cli_a7a26c83-eb1b-422b-92c1-469c1c425f55

Review: PASS @ 9eb336f1ebfb885727d722d3bbcfecf74025c658
Reviewer session: cli_b93c6a22-d7ea-467b-9920-b78252e118bf
