# AFS-W3-06 CONFIG-X vendor slug default scan record (FRZ-CFG-02/06/08)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W3-06)

Base: `fcf3c77d10e0211cba3bff7fb970038fb384c40d` (origin/development). Depends on AFS-W3-05 (merged in #1509, record `AFS_W3_05_SELECTOR_FAIL_CLOSED_RECORD.md`).

## Result

The scan and the 12 negative tests were already delivered by T-IGX-043-F, so no test or scan code changed in this item. State found:

- Scan: `tests/qualification/config_x/_config_x_semantic_production_scan.py` (commit `304f327df`) scopes the production scan to the FC-3 physical paths (`FC3_SCOPED_PHYSICAL_PATHS`, `test_fc3_nine_paths_declared`), records one finding per hit outside them (`discover_fc3_outside_scope_vendor_findings`, disposition `outside_scope_record`), and applies the LAB exemption syntactically (only a `lab_opt_in` argument; corrective tests `test_corrective_lab`, `test_fc3_f01_*`).
- Tests: `tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py` holds `NT-FC3-CX1..CX12` (added `304f327df`, later corrective F01-F08 tests in `e315f3688`, `db82ca86d`, `09ea71934`). Tests only, no identity allowlist entry changed.
- Nothing was missing from the scope, so the scan was not extended; extension would only duplicate the existing outside-scope record.

## RED / GREEN

| Row | Tree | Command | Exit | Result |
|---|---|---|---|---|
| RED | scratch worktree at `304f327df^` (`42757f9d2`, parent of the delivering commit; removed afterwards) with the 12-test file taken from `304f327df` | `uv run pytest tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py -q` | 2 | collection ERROR: `ImportError: cannot import name 'EXPECTED_RESIDUAL_FINGERPRINTS'` from the pre-delivery scan; no NT-FC3-CX test can run, so all 12 are red |
| GREEN | HEAD (this branch) | same file | 0 | 112 passed (including NT-FC3-CX1..CX12) |
| GREEN, directory | HEAD | `uv run pytest tests/qualification/config_x/test_config_x_*.py -q` (all 8 files of the directory; the repo guard refuses a bare directory argument, the explicit file list is the same set) | 0 | 195 passed, 2 warnings (247 s) |

## Expected-residual list (explicit)

Scoped gate result at HEAD: `evaluate_fc3_scoped_gate()` returns ok, 3 expected residuals, 0 unexpected (pinned by `test_nt_fc3_cx7_repo_scoped_gate_expected_residual_inventory`).

Expected residuals inside the scoped paths (E1 and E2 are unguarded public accessors; E3 is a refused class default):

| # | Path | Symbol | Value |
|---|---|---|---|
| E1 | `intergrax/rag/embedding/registry/provider_authority.py` | `lab_embedding_provider_slug()` (line 19; returns `_LAB_EMBEDDING_PROVIDER`) | `ollama`. Public accessor with no argument, not guarded by `LabSelectorOptIn`; any caller gets the slug. Scanner disposition `OPEN_SYNTACTIC_RESIDUAL` (`_config_x_semantic_production_scan.py` lines 874-875) |
| E2 | `intergrax/rag/vectorstore/bootstrap/integration_vectorstore.py` | `lab_inmemory_vector_store_slug()` (line 103; returns `_LAB_INMEMORY_VECTOR_STORE_SLUG`) | `inmemory`. Public accessor with no argument, not guarded by `LabSelectorOptIn`. Scanner disposition `OPEN_SYNTACTIC_RESIDUAL` (same lines) |
| E3 | `intergrax/runtime/interactions/verification/factory.py` | `InboundVerifierSettings.mode` | `none` (expected residual, `EXPECTED_RESIDUAL` disposition; class default; `create_inbound_verifier` refuses it without a laboratory opt-in) |

Recorded findings outside the scoped paths (one per hit, `test_fc3_outside_scope_cloud_adapter_slugs_recorded`):

| # | Path | Symbol | Value |
|---|---|---|---|
| O1 | `intergrax/integrations/providers/cloud_platform/aws/adapter.py` | `_AwsCloudPlatform.slug` | `aws` |
| O2 | `intergrax/integrations/providers/cloud_platform/azure/adapter.py` | `_AzureCloudPlatform.slug` | `azure` |
| O3 | `intergrax/integrations/providers/cloud_platform/gcp/adapter.py` | `_GcpCloudPlatform.slug` | `gcp` |

These are adapter identity slugs of the adapter's own class, not selector defaults; recorded, not changed.

Open residual found in review (not detected by the scan, not changed here):

| # | Item | Disposition |
|---|---|---|
| R8 | `intergrax/applications/_shared/package_wiring.py` lines 78-87: in the `wiring_fails_closed(env)` branch (the guarded posture) `embedding_provider` is bound to `ollama` through `lab_embedding_provider_slug()`, i.e. E1 is consumed without an opt-in | owner: the applications wiring owner. Fixing it is a code change outside this tests-only item; proposed follow-up: bind an explicit environment or `LabSelectorOptIn` value there and make E1/E2 require an opt-in argument |

Carried from AFS-W3-05 (outside the CONFIG-X scoped paths, not detected by this scan, not changed):

| # | Item | Disposition |
|---|---|---|
| R5 | `vision_profile_from_env` (`intergrax/model_inference/registry/vision_profile.py`) returns OpenCV when both vision env variables are unset or empty | documented local deterministic default; fail-closed would change a documented contract: Operator or requirement decision |
| R6 | `resolve_live_vision_profile` (`intergrax/applications/_shared/modality_production_resolver.py`) same OpenCV default | same as R5 |
| R7 | `integration_tool_wiring.py` labels an already supplied speech backend `stub` when no slug is selected or inferable | label only, selects nothing; provenance mislabel risk, candidate for the modality owner |

## Decision row

| Decision | Status |
|---|---|
| Change of what a CONFIG-X gate means (pass/fail semantics, widening the residual set, making R5/R6 fail closed, dropping the lab exemption) | Operator-reserved (C-GATE, C-DEC); not done here. This item only records evidence; no assertion was changed or loosened. |

## Scan counts and path scope

- Outside-scope findings: `discover_fc3_outside_scope_vendor_findings()` returns exactly 3 findings in total (O1-O3 above), so the list is complete for this scan.
- Path count: the specification text says eight paths; `FC3_SCOPED_PHYSICAL_PATHS` declares nine and `test_fc3_nine_paths_declared` pins 9 (the nine are the embedding authority, profile and resolver, the vector store bootstrap, notification backend contract, inbound verifier factory, guardrail factory and the two vision adapters `triton_vision.py` and `huggingface_inference_vision.py`). The implemented list is a superset of the spec count; reconciling the specification wording is left to the specification owner, no scope was narrowed.
- The 12-test file on its own: exit 0, 112 passed (186 s), run once on its own at the final tree (the 195 in the directory run include these 112).
