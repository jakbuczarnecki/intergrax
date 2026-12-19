# T-IGX-191-A | known-red rows KR-15..19, KR-24: current-head disposition

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
History: preserve

## Scope

Re-run KR-15..19 and KR-24 on `26dcea239` and record the result in the known-red register (roadmap 5.1 row
"Known-red fixes"). Documentation only: no class change, no expected-red entry, no product or test change.

- KR-16, KR-17, KR-18, KR-19: nodes green; marked resolved in the form already used for KR-24 (disposition stays FIX).
- KR-24: green; already marked resolved.
- KR-15: still red (COMPAT-X inventory drift), stays open.

## Test contract

- `uv run pytest tests/unit/runtime/integrations/test_document_store_vendor_category_cutover.py tests/unit/architecture/test_ebh_2d_d_application_contract_surface_recertification.py tests/unit/architecture/test_wa_kr18_contract_root_no_shared_import.py tests/unit/applications/test_mcp_surface_opt_in.py tests/unit/scaffold/test_scaffold_package_contract_authority.py tests/unit/test_dep1_dependency_foundation.py tests/qualification/pdc_x/p6_repair tests/integration/rag/document_loaders/test_fixture_dataset_ingestion.py tests/integration/rag/document_loaders/parsers/test_image_smart_document_handler.py`: 166 passed, 1 failed (not a KR node, see Open items).
- `uv run pytest tests/contract tests/qualification/compat_x tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py tests/unit/applications/test_harness_evaluation_wiring.py -p no:randomly`: 450 passed, 24 failed (KR-15).

## `test_wf_fail_closed.py` (T-IGX-043-J plan 4.2)

Dropping the file is justified; it is not written. Its only definition (commit `a667e6dd7`) is a container for
`NT-WF-OWN-*` / `NT-WF-PLG-*` negatives "when FRZ row owners are scheduled". No node with those ids was ever
defined, so no contract determines an assertion. The OWN, PLG, PRD and TEN obligations of the ticket are carried
by the `NT-OWN-02-1`, `NT-PLG-*`, `NT-PRD-08-1` and `NT-WF-A*` tests recorded in T-IGX-043-J; `NT-PRD-08-2`
remains uncovered there and is not part of this file.

## Open items

- KR-15 repair: the COMPAT-X pins move with product changes; re-pin and classify at the last product change before
  G2 (precedent T-IGX-041-L). Two new shim paths are under `intergrax/runtime/events/`.
- Not a known-red row: `intergrax/runtime/governance/sqlite_execution_metrics_store.py` (T-IGX-120-A) has no entry
  in `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py`; three gates are red
  (`test_ebh5_q09_sqlite_touchpoints_fully_accounted`, `test_ebh5_proof_sqlite_closed_world_accountability`,
  `test_the_sqlite_artifact_store_is_registered_as_a_touchpoint`). The classification needs an owner decision.

## Write set

- `docs/project/maintainers/qualification/arch_freeze_program/KNOWN_RED_REGISTER.md`
- `docs/project/maintainers/qualification/arch_freeze_program/known_red_register.v1.json`
- `docs/project/maintainers/qualification/arch_freeze_program/SOURCES.sha256`
- `governance/tickets/T-IGX-191-A.md`

## Lifecycle state

quality_gate

## Review

Pending independent review.
