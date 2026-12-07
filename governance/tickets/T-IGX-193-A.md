# T-IGX-193-A | ARCH-FREEZE pre-G2 gate nodes: VALIDATOR-HARDEN, PT-G01, TYP-MEASURE, CLOSED-WORLD, PT-G02

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
History: preserve

## Scope

Roadmap sections 5.2 and 5.3. Each node was checked against the tree before any work.

- T-AF2-VALIDATOR-HARDEN: the one node with missing code. Findings 2-5 of the wave5 R2 review of
  `verify_arch_freeze_plan_traceability.py` are fixed red-first. Every change only adds a rejection.
- PT-G01, T-AF2-TYP-MEASURE, T-AF2-CLOSED-WORLD, PT-G02: verification and a dated disposition in the node ledger.
  No ratchet baseline, reduction target, closed-world disposition file or existing gate is changed.

## Test contract

- `uv run pytest tests/unit/governance/test_arch_freeze_plan_traceability.py`
- `uv run python scripts/governance/verify_arch_freeze_plan_traceability.py`
- `uv run pytest` over the PT-G01, PT-G02, TYP ratchet and closed-world test files named in the ledger section.
- `uv run ruff check` on the changed Python files.
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `governance/tickets/T-IGX-193-A.md` (new)
- `scripts/governance/verify_arch_freeze_plan_traceability.py`
- `tests/unit/governance/test_arch_freeze_plan_traceability.py`
- `docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`

## Out of scope

Product paths, `.github/`, roadmap, Operator decision register, `typ_ratchet_baseline.v1.json`, the closed-world
dispositions file, the construction gate (S9), FRZ promotion, review record, merge.

## Lifecycle state

quality_gate

## Review

Pending: independent review by a session that did not implement.

Review: PASS @ a9c90aaffa4e6f1449cc757e0c33e5622d150811
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
