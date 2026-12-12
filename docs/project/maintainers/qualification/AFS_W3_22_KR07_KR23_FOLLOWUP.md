# AFS-W3-22 follow-up: KR-07 and KR-23

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W3-22).

Measured at development `8794fa531`. This record changes no product code, test or register file. The row updates below are proposals for the register owner (PRs #1421 and #1540 edit the register files).

## KR-07: stays FIX-OPEN, one more red found

### Method and its limit

The three test files of the CI job `durable-diagnostics-external-proof` were run against a local in-memory stand-in for the MongoDB document store. The stand-in is scratch tooling, not committed. It shows source defects that do not depend on MongoDB. It is **not** a MongoDB, replica-set or Docker proof and supports no FIXED status.

### Results

| File (`tests/integration/applications/architecture/`) | Result against the stand-in |
|---|---|
| `test_harden_1c_durable_problem_restart_proof.py` | 1 passed |
| `test_harden_2c_durable_problem_lifecycle_concurrency_proof.py` | 3 passed (the `indexed_subject_refs` fix from #1419 holds) |
| `test_harden_4f_mongo_problem_store_failure_e2e.py` | 1 failed while composing the host |

The last dispatched run of the job (48397354105, `e3d7389e8`) failed in the 2C step, so the 4F step never ran there. With 2C fixed, 4F runs next and fails.

### HARDEN-4F: three composition gaps, in order

`build_harden_4f_mongo_product_host` calls `create_governed_contractor_backend_app` directly, and the strict host now refuses that composition:

1. `ExecutionContinuationError`: production composition requires an explicit `ExecutionContinuationStateStore`.
2. After injecting a durable continuation store: `ConfigurationError: OTLP export requires non-empty otlp_export_endpoint`. The CI job sets no endpoint.
3. After giving the test an endpoint and a no-network transport: `StrictAgentContractAuthorityError: STRICT agent contract resolution requires revision-bound authority`.

In strict mode the factory obtains that authority only through a `ProductionProcessComposition` with a serving runtime handoff. The sanctioned serving session (`open_gca_strict_production_serving_session`) takes no injected document store, which the proof needs for MongoDB.

The experimental edits for gaps 1 and 2 were reverted: they cannot turn 4F green without a decision on gap 3.

### Decision needed (owner of the strict composition boundary)

- Recommended: give the proof a sanctioned strict composition that accepts the MongoDB document store, then rebase 4F on it. Cost: a design step and a composition change.
- Alternative: compose 4F with the lab compatibility contract authority. Cheaper, but the proof then no longer covers the product strict host.

### Same symptom outside this row

`tests/integration/runtime/test_harden_4c_clean_diagnostic_host_e2e.py` fails at the same base with the OTLP `ConfigurationError` (gap 2). It uses `build_diag_final_product_host`, as the other `harden_4*` and `diag_final` host tests do; those were not run. `EC17_EVIDENCE_RECEIPT.md` (X3) lists the same error for other tests as ARCH-FREEZE work.

### Proposed register update

KR-07: keep `red_class` FIX-OPEN. Add to `evidence_delta`: 1C and 2C pass against an in-memory stand-in at `8794fa531`; 4F is red at composition (the three gaps above). Closing needs the 4F composition decision and then a green dispatch of the job.

## D5: strict composition over MongoDB (accepted)

The Operator accepted the recommended option. The strict serving session now takes a caller-owned platform `DocumentStore` (`platform_document_store`), which must be conditional and partition-atomic; the lab compatibility authority is not used. HARDEN-4F composes the product STRICT host through that session, with the revision-bound authority, the durable continuation store and the real OTLP transport exporting over HTTP to a loopback receiver. External work and collaborative work providers are the strict qualification fakes.

One 4F assertion followed a stale event shape: `error_type` is read from `payload["data"]` of `platform.diagnostic.subsystem_failure.v1`.

The MongoDB proof is the dispatched run of `durable-diagnostics-external-proof`; its run id and result are recorded in the pull request. This document does not claim it.

The three composition gaps above describe the state before this change. `test_harden_4c_clean_diagnostic_host_e2e.py` is not changed by it.

## KR-23: environment only

Files: `tests/unit/applications/test_mcp_surface_opt_in.py`, `test_mcp_surface_opt_in_runtime.py`, `test_mcp_catalog_e2e_hung_server_qualification.py`.

| Environment | Result |
|---|---|
| `dev-ci` without the `mcp` extra | 15 passed, 1 skipped, 1 failed (`test_mcp_enabled_factory_mounts_mcp_route_when_available`, `MCPDependencyError`) |
| `uv run --extra mcp` | 32 passed, 0 failed, 0 skipped |

No product or test defect remains. The test was not changed and no skip was added.

Proposed register update: KR-23 from NARROWED to PROVEN-ENV (red only when the `mcp` extra is not installed; green with it).
