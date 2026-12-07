# T-IGX-211-A | ARCH-FREEZE D12 golden dataset admission and D14 construction gate

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- D12 (PDC-D5-R002): golden dataset content is read through a root-confined reader, checked with `verify_content`,
  parsed strictly and matched on dataset id, version and scenario ids; any mismatch raises. The Phase V governance
  report loads every dataset of its bundle against a pinned digest.
- D14 (PT-G01 S9): closed-world AST gate over `RuntimeContext(...)`, `RuntimeContext.build` and `NexusLoop(...)` in
  `intergrax/`, `agents/`, `applications/`, with a reasoned allowlist; the FRZ-BND-05 scan detects the Nexus
  re-export. No product behaviour change from D14.

## Test contract

- `uv run pytest tests/unit/runtime/architecture/test_golden_dataset_admission.py tests/unit/architecture/test_rw_gates_golden_dataset_content_admission.py tests/unit/architecture/test_rw_gates_construction_ownership.py tests/unit/architecture/test_rw_bnd05_runtime_context_construction.py tests/unit/runtime/architecture/test_evaluation_assets.py tests/qualification/pdc_x/d5/test_d5_contracts.py`

## Write set

- `docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`
- `governance/tickets/T-IGX-046-H.md`
- `governance/tickets/T-IGX-051-F.md`
- `governance/tickets/T-IGX-211-A.md`
- `intergrax/runtime/architecture/golden_dataset_admission.py`
- `scripts/release/golden/core_v1.json`
- `scripts/release/phase_v_governance_report.py`
- `tests/unit/architecture/test_rw_bnd05_runtime_context_construction.py`
- `tests/unit/architecture/test_rw_gates_construction_ownership.py`
- `tests/unit/architecture/test_rw_gates_golden_dataset_content_admission.py`
- `tests/unit/runtime/architecture/test_golden_dataset_admission.py`

## Out of scope

- A runtime eval run that consumes `GoldenDatasetAsset` (eval runs still take an in-memory `EvalDataset`).
- Constructions through `getattr`, dynamic imports, subclasses or a class passed as a value.
- `tests/unit/scripts/test_phase_v_closeout_gate.py` points at the old script path and fails independently of this
  package; merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ cc722aa24eb419fded2fdb6d150076342586c032
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
