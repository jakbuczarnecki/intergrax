# AFS-W3-05 vendor/provider selector fail-closed record (FC-3)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W3-05)

Base: `cb8551a9ff36f2c1a5eec1f2f089c0b00e5435a3` (origin/development). Depends on AFS-W3-04 (merged, see `AFS_W3_04_STRICT_WIRING_RECORD.md`). Prior delivery context: T-IGX-043-C (`AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md`, row W3-05 was PARTIAL-VERIFIED).

## Result

The FC-3 selector paths (embedding, vector store, notification, inbound verifier, guardrail, LLM registry) were already fail-closed by the T-IGX-043-C Parts A-F. One defect remained and is fixed here: `create_chained_guardrail_backend` silently dropped empty-string slugs (F11). The vision environment selector keeps a documented OpenCV default, recorded as residuals R5 and R6 (not fixed). This item adds red evidence per part, a negative-test matrix (`tests/unit/architecture/test_afs_w3_05_selector_fail_closed_matrix.py`) and the residual list. No existing assertion was changed.

## Method

- GREEN: current tree, one run, one shell: the six per-part FC-3 test files plus `tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py`.
- RED: scratch worktree under `<parent>/_wt/intergrax/` (since removed) at the same base; the non-test source files each fix commit touched were restored to that commit's first parent (`git checkout <fix>^1 -- <files>`), the current tests were left in place. Where the pre-fix tree lacks symbols the new test imports, collection fails with `ImportError` (RED by import, listed as ERROR); the remaining files ran and failed on assertions.

## Findings

| # | Selector (path) | Pre-fix behaviour | Fix commit | Status | Evidence |
|---|---|---|---|---|---|
| F1 | Embedding provider: `intergrax/rag/embedding/runtime/resolver.py`, `registry/provider_authority.py`, `environment_wiring.py` | unset provider defaulted to `ollama` (matrix RED: `UnknownIntegrationError: 'ollama'` path) | `1ac145981` (Part A) | already fixed | RED: pre-fix `provider_authority.py` has no `lab_embedding_provider_slug`, so `test_fc3_embedding_selector_fail_closed.py` errors at import (collection ERROR); matrix `[embedding]` FAILED. GREEN below |
| F2 | Vector store: `intergrax/rag/vectorstore/bootstrap/integration_vectorstore.py` | missing slug silently built in-memory store | `77cd629eb` (Part B) | already fixed | RED: `test_nt_fc3_v1_empty_profile_requires_binding`, `test_nt_fc3_v4_manager_without_profile_or_env_raises` FAILED; matrix `[vector_store]` FAILED (no raise) |
| F3 | Notification backend: `intergrax/runtime/notifications/factory.py`, `backend_contract.py` | unset backend defaulted | `24cd7fc53` (Part C) | already fixed | RED: `test_fc3_notification_selector_fail_closed.py` collection ERROR (pre-fix tree lacks the opt-in contract); matrix `[notification]` FAILED (no raise) |
| F4 | Vision: `intergrax/model_inference/`, `intergrax/tools/providers/vision/` | silent stub/zero-detection fallback | `bfd73a466` (Part D) | already fixed | RED: `test_fc3_vision_fail_closed.py` collection ERROR (`ImportError: VisionAdapterCapabilityError`) |
| F5 | Inbound verifier: `intergrax/runtime/interactions/verification/factory.py`, host factories | unset mode defaulted to `none` | `82ad38332` (Part E) | already fixed | RED: `test_fc3_inbound_verifier_fail_closed.py` collection ERROR (`ImportError: lab_embedding_provider_slug` through wiring); matrix `[inbound_verifier]` FAILED (no raise) |
| F6 | Guardrail: `intergrax/integrations/providers/llm_guardrail/_factory.py` | unknown slug fell back to stub/pattern scanner | `12be340b6` (Part F) | already fixed | RED: `test_nt_fc3_gr1..gr5` all 5 FAILED; matrix guardrail 3 cases FAILED (no raise) |
| F7 | LLM adapter registry: `intergrax/llm_adapters/llm_provider_registry.py`, `contracts/llm_provider.py` | none (unknown or empty provider raises) | n/a | already fixed (never defaulted) | GREEN matrix `test_afs_w3_05_llm_adapter_registry_unknown_or_empty_provider_raises` (3 cases); older tests `test_llm_provider_registry.py`, `test_llm_provider_identity.py` unchanged |
| F8 | `LabSelectorOptIn` empty or blank selector | none (raises) | `1b46b0a3d` (foundation) | already fixed | GREEN matrix `test_afs_w3_05_lab_opt_in_rejects_empty_selector` (2 cases) |
| F11 | Chained guardrail: `intergrax/integrations/providers/llm_guardrail/_factory.py` `create_chained_guardrail_backend` | empty-string slugs filtered out silently (`if slug`), so an empty slug plus a valid one built a single backend | this PR | fixed here | RED (fix reverted): `test_afs_w3_05_chained_guardrail_empty_slug_raises[]` FAILED (1 failed, 31 passed); GREEN with fix. Whitespace slug was never dropped. Caller `guardrail_runtime_bridge.py` passes only non-empty slugs |
| F12 | Vision provider: `intergrax/model_inference/registry/vision_profile.py` (`VisionProfile`, `vision_profile_from_env`) | unknown, empty or `stub` slug raises; both env variables unset or empty returns OpenCV | n/a | unknown/empty/stub: already fixed; unset: residual R5 | GREEN matrix: `test_afs_w3_05_vision_profile_unknown_or_empty_slug_raises` (3), `test_afs_w3_05_vision_env_unknown_or_stub_raises` (2); `test_afs_w3_05_vision_env_unset_keeps_documented_opencv_default` pins the default. These behaviours were never defective, so this is a non-regression pin, not a RED/GREEN |
| F9 | CONFIG-X FC-3 gate input: `tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py` | n/a | T-IGX-043-C / F-series | already fixed | GREEN 12 `NT-FC3-CX1..CX12` plus the scoped-gate checks (inside the 173 below) |
| F10 | Environment wiring (`environment_wiring.py`, `rag_lab_opt_in.py`, `package_wiring.py`, `notification_wiring.py`, `interaction_wiring.py`) | n/a | Parts A-E; STRICT embedding binding in AFS-W3-04 | already fixed | covered by F1, F3, F5 files |

## RED/GREEN counts

| Run | Command (abridged) | Exit | Counts |
|---|---|---|---|
| GREEN, FC-3 per-part and CONFIG-X FC-3 files | `uv run pytest <6 per-part fc3 files> tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py -q` | 0 | 173 passed |
| GREEN, new matrix | `uv run pytest tests/unit/architecture/test_afs_w3_05_selector_fail_closed_matrix.py -q` | 0 | 14 passed |
| RED, six per-part files at pre-fix sources (`--continue-on-collection-errors`) | scratch worktree | 1 | 7 failed, 2 passed, 4 collection errors (embedding, notification, vision, inbound) |
| RED, first matrix revision (14 tests) at pre-fix sources | scratch worktree | 1 | 7 failed, 7 passed (the passes are cases that never defaulted: unknown embedding slug, empty embedding profile, LLM registry 3, LabSelectorOptIn 2) |
| GREEN, matrix revision 2 (32 tests incl. vision, vector store, notification and inbound env, chained guardrail) plus `tests/unit/integrations/providers/llm_guardrail`, `test_harness_guardrail_wiring.py`, `test_llm_guardrail_contract.py`, `test_fc3_vision_fail_closed.py` | one `uv run pytest` | 1 | 121 passed, 3 failed; the 3 failures (`test_chained_backend_blocks_on_primary`, `test_chained_backend_slug_joins`, `test_nemo_guardrails_pattern_fallback_without_colang`) fail in `_require_vendor_engine` (`llm_guard` / `nemo_guardrails` vendor engine not installed in this venv), before any chained-slug logic: unreachable from this diff, pre-existing in this environment |
| RED, chained empty slug with the `_factory.py` fix reverted | `uv run pytest <matrix>` | 1 | 1 failed, 31 passed |

The scratch worktree was removed after the runs.

## Probe (current tree, no ambient selector env)

Probed by script and now pinned in the matrix: guardrail (empty, whitespace, unknown), embedding (unset, unknown slug, empty profile provider), vector store (unset; unknown, empty and whitespace profile slug), notification and inbound verifier (unset; unknown, empty and whitespace environment value), LLM registry (unknown, empty), `LabSelectorOptIn` (empty, blank), vision (unknown, empty, `stub`). Not probed here: the embedding environment variable path beyond `provider_id`, and notification and inbound selection through programmatic settings objects (covered by the existing `test_fc3_*` files).

## Residual list (explicit)

1. Three expected CONFIG-X residuals, laboratory-only and test-pinned by `test_nt_fc3_cx7_repo_scoped_gate_expected_residual_inventory`: `InboundVerifierSettings.mode = InboundVerifierMode.NONE` (class default; `create_inbound_verifier` refuses `none` without a laboratory opt-in), `_LAB_EMBEDDING_PROVIDER = ollama` and `_LAB_INMEMORY_VECTOR_STORE_SLUG = inmemory` (returned only for an explicit `LabSelectorOptIn`). Disposition is owned by AFS-W3-06.
2. Cloud adapter slugs `aws`, `azure`, `gcp` outside the nine scoped paths, recorded by `test_fc3_outside_scope_cloud_adapter_slugs_recorded`; AFS-W3-06 scan.
3. `intergrax/applications/_shared/integration_tool_wiring.py` falls back to the label `stub` when a supplied speech backend has no selected or inferable slug. This labels an already supplied backend, it is not a selector, and it selects nothing; the label can mislabel audit provenance. Not changed (outside the AFS-W3-05 selector scope); candidate for the AFS-W3-06 scan.
4. Row-level red for INT9-INT12 and the G6 audit and GR3/GR5 patch residuals named in `AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md` are not reproduced here; F6 shows red for GR1-GR5.
5. Vision environment selector keeps a silent default (R5, owner: AFS-W3-06 scan and the modality owner): `vision_profile_from_env` (`intergrax/model_inference/registry/vision_profile.py`; `INTERGRAX_VISION_PROVIDER` and legacy `INTERGRAX_VISION_ADAPTER` both unset or empty) returns `VisionProvider.OPENCV`. Kept because OpenCV is the documented deterministic local default (`docs/project/architecture/satellites/MODALITY_tool_surface_detail.md`) and `modality_wiring.py`, `model_inference/bootstrap.py`, `tools/providers/speech/bundle.py` and `test_celery_modality_execution.py` rely on it; it is a local, non-vendor, non-fabricating engine. Failing closed would change a documented contract and needs an Operator or requirement decision. Unknown and `stub` values do raise.
6. `resolve_live_vision_profile` (`intergrax/applications/_shared/modality_production_resolver.py`, used by `modality_product_worker_wiring.py`) has the same OpenCV default when no remote endpoint is configured and `INTERGRAX_VISION_PROVIDER` is unset (R6); same reason and owner as R5. Both files are outside the CONFIG-X scoped paths.
7. `create_chained_guardrail_backend` whitespace-only slugs were never dropped; only the empty string was, now fixed (F11).
8. The independent review PASS required by the acceptance is run by the orchestrator, not by this record.
