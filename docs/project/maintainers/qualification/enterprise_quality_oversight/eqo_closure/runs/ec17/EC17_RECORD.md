# EC-17 record: W2 items, work areas and findings

Ref: governance/tickets/T-IGX-372-A.md

The first branch commit cites T-IGX-297-A; that id was taken by mandate M-008 (#1121), so the package continues as T-IGX-372-A.

**Verdict: PARTIAL. EC-17 is NOT accepted and not closed.** The Operator ended roadmap execution before a complete rerun; this is a record of what was and was not run.

## What was and was not run

All revisions are commits of the package branch, not of `development`.

| Revision | Run | Not run |
|---|---|---|
| `524afcb3c` | all 25 probes (WB01-WB12, W2-01..13) with the original commands | W2 commands widened later |
| `533f4873c` | widened probes W2-01, 03, 04, 05, 07 ([`RESULTS_WIDENED.json`](RESULTS_WIDENED.json)) | widened W2-08 and W2-10; every other probe |
| `9f371a0e1` | WB01-WB06, then stopped by the Operator (logs only, no results file): WB01 37 passed 1 skipped; WB02 74 passed 1 skipped; WB03 39 passed; WB04 13 passed; WB05 23 passed (hash preregistered); WB06 32 passed | WB07 interrupted; WB08-WB12 and all W2 |

No probe was run on a `development` revision or on the merge result of this branch.

`development` was merged into this branch afterwards (up to `47952a9ef`), including #1151 (`453e317af`, T-IGX-351-A, Package B exit code) and #1153 (`b44adc3b5`, red tests of the W3 closure). Red results below may no longer reproduce; they were not rerun, so none is reclassified.

Review of `deeb11cc8` found two gaps in the original W2 probes: W2-07 ran no 043-B fc2 test and W2-05 ran 1 of 4 WD test files. Both probes were widened and passed at `533f4873c`.

The widened W2-08 and W2-10 preregistrations were withdrawn because they were never run, so their manifests hold the original commands. Contract tests never run by any probe: W2-08 `test_e05_role_separation_identity.py`, `test_iiac_g0_inventory.py`; W2-10 `test_ac3_phase5_production_lifecycle_e2e.py`, `test_production_registry_startup_ac3_final.py`.

## Original run

- Tested revision: `524afcb3cd2466e3b049bd795ba79fb930f4f53b`, tree `636251629aaba211dae4a42d53773c77f6479baa`, `Windows-AMD64-py3.12.11`.
- Product code equals `development` `c2830d9dd`; the difference is the W2 manifests, the probe runner, its test and the ticket.
- Command: `uv run --frozen --no-sync python -m scripts.qualification.ec_evidence_reuse run --out .tmp/proof/ec17/524afcb3c` (exit 1 because four probes are red).
- Every probe except WB05 matched its preregistered command hash; the WB05 manifest had none at that revision (`matches_preregistration=false`). Full commands, hashes, failures and finding ids: [`RESULTS.json`](RESULTS.json).
- Extra run for W2-01: `uv run --frozen --no-sync pytest tests/unit/runtime/nexus/test_od_037_guard_human_decision_persistence.py -q --tb=line` at `f0a3016f9` (documentation-only changes over the tested revision): 4 passed, exit 0.

## W2 items

| Item | Status | Command hash | Exit | Result | Blocker |
|---|---|---|---|---|---|
| W2-01 | PARTIAL | `90ae69323cd0` | 1 | 3 failed, 163 passed in 176.28s (0:02:56) (widened, `533f4873c`) | Widened probe is red: `test_npsc42_harness_host_platform_bootstrap_has_no_trace_type_suppression`, `test_product_host_runtime_attaches_required_diagnostics`, `test_destructive_product_without_runtime_events_fails_closed`. `OD-031=A` (explicit fail-closed on the unset UAEP assembly path, `uaep_executor.py`) is listed open and no closing change was identified. `OD-037-GUARD=A` is closed: its 4 negative tests (`8bead01d0`, on `development` via `f52eb70e8`) passed at `f0a3016f9` (see below) |
| W2-02 | PARTIAL | `746d8f860584` | 0 | 20 passed in 12.43s | `WL-K1-B-04`, `WL-K3-05`/`10` CI wiring: open in `EQO_W2_TRAIN_VERIFICATION.md` (2026-11-26), not re-verified here |
| W2-03 | PARTIAL | `c26e7b27e4ec` | 1 | 1 failed, 86 passed, 1 warning in 26.70s (widened, `533f4873c`) | `test_pb_s13_uvicorn_normal_return_surfaces_close_failure` is red (product defect, T-IGX-351-A) |
| W2-04 | PARTIAL | `5237da2d30d7` | 1 | 1 failed, 195 passed, 1 warning in 49.56s (widened, `533f4873c`) | `test_me15_bound_skill_composition_uses_canonical_execution_binding` is red |
| W2-05 | EVIDENCED | `31c071a63279` | 0 | 54 passed in 20.51s (widened, `533f4873c`) | none for the named change |
| W2-06 | PARTIAL | `1dc61446d5be` | 0 | 38 passed in 67.40s (0:01:07) | the probe runs 2 of the 7 test files of T-IGX-051-D (#670). Not run by any probe, all under `tests/unit/llm_adapters/`: `test_rw_runtime_stream_open_breaker.py`, `test_rw_runtime_timeout_enforced.py`, `test_rw_runtime_typed_error_contract_v1.py`, `test_rw_runtime_refusal_normalization_matrix.py`, `test_rw_runtime_served_model_attribution.py` |
| W2-07 | EVIDENCED | `66492c3938ac` | 0 | 39 passed in 7.21s (widened, `533f4873c`) | none for the named change |
| W2-08 | PARTIAL | `de89cb83d8e1` | 0 | 131 passed, 1 skipped in 1019.77s (0:16:59) | two contract tests never run (see above); the exit 0 covers the original command only (1 test skipped) |
| W2-09 | PARTIAL | `37e42cee8090` | 0 | 18 passed in 5.93s | `WL-K1-A-05..07` F-1 recovery residuals: open in `EQO_W2_TRAIN_VERIFICATION.md` (2026-11-26), not re-verified here |
| W2-10 | PARTIAL | `20a7de00f2bf` | 0 | 21 passed in 2.51s | `WL-K1-C-09` (A4-007 callers): open in `EQO_W2_TRAIN_VERIFICATION.md` (2026-11-26), not re-verified here; two contract tests never run (see above) |
| W2-11 | PARTIAL | `53dad3b83c61` | 0 | 16 passed in 6.95s | `WL-K1-C-03..04` strict-root supply residuals: open in `EQO_W2_TRAIN_VERIFICATION.md` (2026-11-26), not re-verified here; later merges #1028, #1050, #1056 touch this area |
| W2-12 | PARTIAL | `a73db374d5de` | 0 | 10 passed in 60.32s (0:01:00) | F-1 / F-5 residua: open in `EQO_W2_TRAIN_VERIFICATION.md` (2026-11-26), not re-verified here; probe covers strict persistence wiring only |
| W2-13 | BLOCKED | `1723bd56bb28` | 0 | 3 passed in 3.00s | A4-040 (held by ARCH-FREEZE, external) and F-3 held; probe covers GCA hosted strict serving only |

## Work areas and findings

The table shows the original run at `524afcb3c`. Findings are the 51 of `W3_CONSOLIDATED_AUDIT_PACKET.json`; the finding ids come from that packet, not from `RESULTS.json` (its WB01 `finding_ids` is empty). Evidence is at work-area level; no finding is closed here.

| Area | Findings | Command hash | Exit | Result | Historical audit | Blocker |
|---|---|---|---|---|---|---|
| WB01 | A1-021, A4-015, A4-044, A5-003, A7-030 | `b95cf0cc75c3` | 0 | 37 passed, 1 skipped in 656.90s (0:10:56) | FAIL | independent closure of the findings (B2) |
| WB02 | A4-006, A4-027, A7-009, A7-028, A7-031, A8-006 | `3047a03f34fa` | 0 | 74 passed, 1 skipped in 49.90s | FAIL | independent closure of the findings (B2) |
| WB03 | A3-027, A4-026, A4-031, A4-037 | `dcab81279fde` | 0 | 39 passed, 1 warning in 70.11s (0:01:10) | FAIL | independent closure of the findings (B2) |
| WB04 | A2-047, A5-015, A7-013 | `8b732ccd149b` | 0 | 13 passed, 12 warnings in 204.45s (0:03:24) | BLOCKED | independent closure of the findings (B2) |
| WB05 | A2-009, A3-011, A4-007, A4-020, A7-021 | `174b9735479f` | 0 | 23 passed in 417.60s (0:06:57) | BLOCKED | not preregistered in this run; preregistered afterwards and 23 passed at `9f371a0e1` (log only); independent closure of the findings (B2) |
| WB06 | A4-025, A4-042, A5-002 | `51d8f0b813cc` | 0 | 32 passed in 544.72s (0:09:04) | FAIL | independent closure of the findings (B2) |
| WB07 | A2-043, A2-049, A4-034, A4-045 | `cf4a7b80c122` | 1 | 1 failed, 56 passed, 1 skipped in 88.66s (0:01:28) | FAIL | `test_harness_01`: runtime tool invoker reference files not classified (qualification gate) |
| WB08 | (none) | `536729a678d9` | 0 | 44 passed in 11.00s | BLOCKED | independent closure of the findings (B2) |
| WB09 | A2-027, A4-040 | `a9361ab19147` | 1 | 1 failed, 65 passed, 13 warnings in 134.98s (0:02:14) | FAIL | `test_pb_s13`: product defect, serving and close both failing leak an `ExceptionGroup` from `main()` (exit 1 instead of 2); serving command held with A4-040; A4-040 is an exact external blocker |
| WB10 | A2-019, A2-030, A5-012 | `e70afb0eeecc` | 1 | 6 failed, 66 passed, 1 skipped in 52.22s | FAIL | trace_x P6: `post_run_governance_binding.py` unclassified in the restart/resume closed world (3 tests); replay_x: production delta and counters not reconciled (3 tests) |
| WB11 | A1-008, A1-012, A1-015, A2-023, A2-024, A2-051, A6-007, A7-003, A7-007, A7-037 | `088a4be905ca` | 1 | 1 failed, 68 passed in 200.45s (0:03:20) | FAIL | `test_xd12`: a PDC-touched product module has no domain check mapping (qualification gate) |
| WB12 | A2-031, A3-019, A4-039, A4-047, A5-010, A8-020 | `cee7f64c024d` | 0 | 33 passed, 1 skipped in 55.33s | BLOCKED | independent closure of the findings (B2) |

Historical FAIL and BLOCKED verdicts are preserved unchanged.

After the run, #1149 (`b4dff076c`) classified `post_run_governance_binding.py`. The coordinating session reported 71 passed for the P6 and STATE-X gates on `68c858946`; this session did not rerun them, so the WB10 result stands.

## Blockers for closing EC-17

- B1: the tested revision is on a package branch, not on `development` (squash merge); rerun on a `development` revision before closure.
- B2: no independent audit of the findings on this revision.
- B3: red probes WB07, WB09, WB10, WB11, W2-01, W2-03, W2-04 (tables above).
- B7: WB05 passed with a preregistered hash only in the stopped run (no results file); W2-06, W2-08 and W2-10 need widened probes preregistered and run.
- B4: partial W2 items 01, 02, 03, 04, 06, 08, 09, 10, 11, 12; W2-13 blocked.
- B5: A4-040 and F-3, held outside EC.
- B6: negative tests run inside the probes but are not mapped finding by finding.

## Blocker owners

Owners are vocabulary ids chosen by the area of what is missing; no person is assigned.

| Blocker | Owner |
|---|---|
| B1 rerun on `development` | `QUAL-X` (implementing session of T-IGX-372-A) |
| B2 independent audit | `QUAL-X` |
| B3 WB07 | `DOMAIN:TOOLS` |
| B3 WB09 | `ARCH-FREEZE` (holds the serving command) |
| B3 WB10 | `TRACE-X` (restart/resume), `ROADMAP-REPLAY-X` (replay counters) |
| B3 WB11 | `PDC-X` |
| B3 W2-01, W2-04 | `QUAL-X` (triage; cause not determined here) |
| B3 W2-03 | `ARCH-FREEZE` (T-IGX-351-A) |
| B4 partial W2 items and W2-02 CI wiring | `ARCH-FREEZE` (owns the `WL-*` batches) |
| B5 A4-040, F-3 | `ARCH-FREEZE` |
| B6 finding-level negative test map | `QUAL-X` |
| B7 WB05, W2-06, W2-08, W2-10 reruns | `QUAL-X` |

