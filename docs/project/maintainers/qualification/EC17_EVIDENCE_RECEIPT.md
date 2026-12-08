# EC-17 evidence receipt (mandate M-003)

**Verdict: NOT ACCEPTED.** Every W2 item and work area has evidence or a named blocker, but two work areas and one W2 probe are red, and no independent audit exists. Historical FAIL and BLOCKED verdicts and the [earlier record](enterprise_quality_oversight/eqo_closure/runs/ec17/EC17_RECORD.md) are unchanged.

## Revisions and commands

| Run | Revision | Command | Exit |
|---|---|---|---|
| R1: all 25 probes | `20702f534` (`development`) | `uv run --frozen --no-sync python -m scripts.qualification.ec_evidence_reuse run --out .tmp/proof/ec17/20702f534` | 1 |
| R2: the four red probes | `5d7f2ad47` (`development` `a5d0e9d4b` plus the fix below) | same module, `--only WB06`, `W2-01`, `WB10`, `WB11` | 0, 1, 1, 1 |
| R3: files no probe had run | `5d7f2ad47` (command sha256 `6912cbb928e5`, computed before the run) | `uv run pytest <9 files> -q --tb=line` (list below) | 0: 288 passed |

All probe command hashes matched preregistration. No probe timed out in R1 or R2, including WB01 (533.78s) and W2-01 (44.58s); the runner limit is 1200s per probe and the earlier timeouts did not reproduce. W2-08 (973.63s) is the closest to that limit.

## Product fix

`resolve_harness_host_runtime_event_persistence` (`intergrax/applications/_shared/harness_host_composition.py`) hid an `EvidencePersistencePort` value behind `cast(RuntimeEventPersistence | None, ...)`. The return type now states both contracts and the cast is gone. This turns `test_npsc42_harness_host_platform_bootstrap_has_no_trace_type_suppression` green.

WB06 failed in R1 only because the optional extra `llm-langchain-ollama` was not installed; with it, 32 passed in R2. No code changed for WB06.

## Work areas

| Area | Result | Hash | Revision | Status |
|---|---|---|---|---|
| WB01 | 37 passed, 1 skipped | `b95cf0cc75c3` | R1 | green |
| WB02 | 74 passed, 1 skipped | `3047a03f34fa` | R1 | green |
| WB03 | 39 passed | `dcab81279fde` | R1 | green |
| WB04 | 13 passed | `8b732ccd149b` | R1 | green |
| WB05 | 23 passed | `174b9735479f` | R1 | green |
| WB06 | 32 passed | `51d8f0b813cc` | R2 | green |
| WB07 | 57 passed, 1 skipped | `cf4a7b80c122` | R1 | green |
| WB08 | 44 passed | `536729a678d9` | R1 | green |
| WB09 | 77 passed | `a9361ab19147` | R1 | green, including `test_pb_s13` (the `ExceptionGroup` finding no longer reproduces); A4-040 stays blocked |
| WB10 | 3 failed, 69 passed, 1 skipped | `e70afb0eeecc` | R2 | red, blocker X1 |
| WB11 | 1 failed, 68 passed | `088a4be905ca` | R2 | red, blocker X2 |
| WB12 | 33 passed, 1 skipped | `cee7f64c024d` | R1 | green |

The finding ids per area are those of the earlier record (51 findings). Evidence is at work-area level; no finding is closed here.

## W2 items

| Item | Result | Revision | Status |
|---|---|---|---|
| W2-01 | 2 failed, 164 passed | R2 | PARTIAL, blocker X3; `OD-031=A` has no identified closing change |
| W2-02 | 20 passed | R1 | PARTIAL: `WL-K1-B-04`, `WL-K3-05`/`10` not re-verified |
| W2-03 | 98 passed | R1 | evidenced |
| W2-04 | 196 passed | R1 | evidenced |
| W2-05 | 54 passed | R1 | evidenced |
| W2-06 | 38 passed, plus 5 files in R3 | R1, R3 | evidenced |
| W2-07 | 39 passed | R1 | evidenced |
| W2-08 | 131 passed, 1 skipped, plus 2 files in R3 | R1, R3 | evidenced |
| W2-09 | 18 passed | R1 | PARTIAL: `WL-K1-A-05..07` not re-verified |
| W2-10 | 21 passed, plus 2 files in R3 | R1, R3 | PARTIAL: `WL-K1-C-09` (A4-007 callers) not re-verified |
| W2-11 | 16 passed | R1 | PARTIAL: `WL-K1-C-03..04` not re-verified |
| W2-12 | 10 passed | R1 | PARTIAL: F-1 / F-5 residua not re-verified |
| W2-13 | 3 passed | R1 | BLOCKED: A4-040 and F-3 |

R3 files: `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py`, `tests/unit/applications/test_production_registry_startup_ac3_final.py`, `tests/unit/governance/test_e05_role_separation_identity.py`, `tests/unit/governance/test_iiac_g0_inventory.py`, and `test_rw_runtime_{refusal_normalization_matrix,served_model_attribution,stream_open_breaker,timeout_enforced,typed_error_contract_v1}.py` under `tests/unit/llm_adapters/`.

## Exact blockers

| Id | Blocker | Owner |
|---|---|---|
| X1 | `roadmap_replay_x`: `test_replay_x_prod_delta_empty_since_dup_x`, `..._closure_counters_computed`, `..._b6_r2_reconciliation_zero` (product delta since the DUP-X pin; blocker B1 of the EC-08 receipt) | EC-08 |
| X2 | `compat_x` `test_cx_r2_final_gate_passes_on_current_head`: `unclassified_candidates=5`, `closed_world_discovery_parity=False`. Green in R1, red after `development` advanced to `a5d0e9d4b` | EC-08 |
| X3 | `test_diag_platform_adoption_gate.py`: `test_product_host_runtime_attaches_required_diagnostics`, `test_destructive_product_without_runtime_events_fails_closed`; `ConfigurationError: OTLP export requires non-empty otlp_export_endpoint` (`runtime_event_delivery_wiring.py:112`) | ARCH-FREEZE (OTLP composition) |
| X4 | A4-040 and `applications/*/package_b_strict_production_serving_command.py` held; not edited | ARCH-FREEZE |
| X5 | No independent audit of the findings on these revisions | QUAL-X |
| X6 | Negative tests run inside the probes but are not mapped finding by finding | QUAL-X |

The `trace_x` restart/resume failures and `test_xd12` seen in R1 are green in R2 after `development` advanced; this package did not change them.
