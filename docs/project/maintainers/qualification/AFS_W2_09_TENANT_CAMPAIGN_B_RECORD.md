# AFS-W2-09 Tenant campaign B record (NT-01..NT-16)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-09). Legacy ref: PT-T01.
Base: `development` at 6003cb0db (AFS-W3-18 and AFS-W3-19 merged). Registry SSOT: `tests/unit/campaign_b/_pt_t01_matrix.py`.

## Run

One `uv run pytest -q` over the registry and contract files of `tests/unit/campaign_b/`, every ACTIVE and CONDITIONAL tracked file of the matrix, and the two emitter gate files: 212 collected, 211 passed, 1 failed. The failure is `tests/unit/tools/providers/rag/test_rag_retrieve.py::test_rag_retrieve_diagnostics_include_graph_trace_fields` (`ModuleNotFoundError: langchain_core`, missing optional dependency in this environment). It is not the NT-14 node and not reachable from this change; the NT-14 node `test_rag_retrieve_fails_closed_without_request_or_bound_tenant` passed. No broad suite, no xdist, no heavy mode, `fastmcp` not installed and not needed by any matrix node.

## Scenario results

| NT | Finding | Disposition | Result |
|---|---|---|---|
| NT-01 | A4-044 | ACTIVE | PASS |
| NT-02 | A4-015 | ACTIVE | PASS |
| NT-03 | A4-026 | ACTIVE | PASS |
| NT-04a | A4-027 | ACTIVE | PASS |
| NT-04b | A4-026 | HELD_OUT | NOT RUN: reserved Operator decision Q-T01-01 |
| NT-05 | A4-037 | ACTIVE | PASS |
| NT-06 | A4-007 | ACTIVE | PASS |
| NT-07 | A2-049 | HELD_OUT | NOT RUN: reserved Operator decision Q-T01-01 |
| NT-08 | A6-007 | CONDITIONAL (PT-WD owns) | PASS (mapped test) |
| NT-09 | X-ESC-E2 | ACTIVE | PASS |
| NT-10 | X-TLX | ACTIVE | PASS |
| NT-11 | A8-020 | ACTIVE | PASS |
| NT-12 | X-A4-016 | ACTIVE | PASS |
| NT-13 | X-A8-003 | ACTIVE | PASS |
| NT-14 | X-S2b | ACTIVE | PASS |
| NT-15 | X-ESC-E4 | ACTIVE | PASS |
| NT-15e | X-ESC-E5 | HELD_OUT | NOT RUN: conditional PT-WF part JG-5b, Q-WF-15 undecided |
| NT-16 | A7-031 | ACTIVE | PASS |

14 ACTIVE rows and the mapped NT-08 test pass. The three HELD_OUT rows have no test to run or make pass; their code under test is test support outside this item's scope (`tests/qualification/tenant_x/_r1_silent_substitution.py`, `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py`) or an undecided conditional work package. The acceptance "NT-01..NT-16 PASS" is therefore not met for NT-04b, NT-07 and NT-15e; they need an Operator disposition (fixer ticket or accepted residual).

## Tenant-propagation gate emitter

Emitter: `scripts/maintenance/check_runtime_event_tenant_propagation.py` (four emitter files after AFS-W3-19). Negative tests, all passing: `tests/unit/scripts/test_t01_runtime_event_tenant_propagation_emitters.py::test_nt_t01_a4_006_seeded_emitter_without_tenant_is_reported` (a seeded `RuntimeEvent(...)` without `tenant_id` is reported with file and line), `test_invalid_tenant_binding_is_reported` (missing, `None`, empty, blank, comment, string, attribute forms), `test_missing_emitter_file_is_reported`, and `tests/unit/scripts/test_check_runtime_event_tenant_propagation.py`. The gate output (`<file>:<line>: RuntimeEvent missing tenant_id=`, exit 1) is the row input for AFS-W7-06.
