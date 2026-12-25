# Preparation read at the candidate head of repair package 2 (not a verdict)

Item: AFS-W7-05-P165. Work package WP-K (OBS, REG). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

## 1. Head and status

- S = `f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, pull request 2317; not merged, not pinned).
- This read counts for nothing until a verdict is given at a pinned M3 candidate. It changes no row status and no register.
- I made no read at G2 `f8085e40f474460bf00fa8cc0357d539f4cecd53`. Every "last result" below was recorded at the never-pinned candidate `9d91c8120c83b6de36e1d7f164f78e351ee97002` (`WP_K_ROW_AUDIT_VERDICT_9D91C812.md`, legs 1 and 2).
- Delta read: `9d91c812..f8085e40` and `f8085e40..S`, from git. No test run. CI at S not awaited.

## 2. FRZ-REG-06 (FAIL at 9d91c812), fact by fact

| Fact | Still true at S | File and line | Closing action | Held path |
|---|---|---|---|---|
| F1: node `test_l3r8_cross_process_terminal_wins_before_revocation` gave two outcomes on one SHA (runs 51549521490 and 51553389970) | No such observation exists for S. It was made on code whose helper used the default start method; at S both races use a spawn context (commit `0f46843a7c`) | `tests/unit/runtime/external_operations/sqlite_tool_life_l3_r8_cross_process_proof.py:240-248` and `:273-290` | M3 runs that include the node, with one outcome and no new occurrence from S on | no |
| F2: the store opens a connection per use and never closes it; no `OperationalError` handling seen (product share named by the cause record) | Yes | `intergrax/runtime/external_operations/sqlite_tool_life_durable_stores.py:69-71`, `with _connect(...)` at `:264` to `:532`; file unchanged since 9d91c812 | None needed for the row unless the two outcomes recur; a robustness question otherwise | no |

- The spawn change is not shown to be the repair. The Linux diagnostic record (run 51634083770, at 9d91c812) reproduced no failure with either start method and states the mechanism as not established; the cause record grades "test defect" only as probable; DF-207 records the cause as not established.
- No fact I found at S would alone fail the row. `test_npsc5f_final_head_matches_origin_development` (`tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py:324-325`) is red outside its CI contexts when `HEAD` differs from `origin/development`; it is deterministic in its inputs, so I do not count it here, but it limits reproduction at a pinned SHA.
- Completeness, within bounds: I read the recorded fact, the changed helper and the store connect path; I did not read every test of the repository for nondeterminism, and DF-128 (intermittent SQLite disk I/O error and `test_l3_http_4xx_response_differs_from_lost_ack_uncertainty`, unclassified) stays unread beyond its record.

## 3. All rows

| Row | Last result (at 9d91c812) | At S | Places read | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-OBS-01 | PASS | untouched: cited code and test files unchanged | both deltas; `runtime/events`, `runtime/observability` | No change in the events spine; no emission or correlation line added or removed in product code up to f8085e40 | spine and OTLP sink nodes pass |
| FRZ-OBS-02 | PASS | untouched: canonical event and export-failure paths unchanged | same | The metric query port renames (`integrations/contracts/observability_backend.py`, providers, `tools/providers/observability`) rename a read query and its wording only | named nodes pass |
| FRZ-OBS-03 | PASS | untouched: `runtime/diagnostics` unchanged | same | No diagnostic authority path changed | named nodes pass |
| FRZ-OBS-04 | PASS | untouched: `runtime/attestation`, events and observability unchanged | same | No change to identity propagation seen | named nodes pass |
| FRZ-OBS-05 | PASS | untouched: cited terminal persistence and conformance files unchanged | same | No terminal event path changed | TRACE-X P6 and spine nodes pass |
| FRZ-OBS-06 | PASS | untouched: cited attribution files unchanged | same | Capacity changes rename resource scope strings and backend resolution; no effect attribution path seen changed | TRACE-X P3 nodes pass |
| FRZ-OBS-07 | PASS | untouched: reconstruction and receipt scope files unchanged | same | No reconstruction path changed | named nodes pass |
| FRZ-REG-01 | PASS | untouched: rollup and its named nodes unchanged | `qual_x` against both deltas | No rollup-referenced file changed | rollup and nodes pass |
| FRZ-REG-02 | PASS | untouched: as REG-01 | same | as REG-01 | as REG-01 |
| FRZ-REG-03 | PASS | untouched: negative control files unchanged | same, `harness_01` | as REG-01 | negative controls pass |
| FRZ-REG-04 | NOT DETERMINABLE | NOT DETERMINABLE (O) | five-allowlist inventory and its owner gates | Inventory files unchanged; an allowlist outside the five changed a key (config-x ambient env gate, backend resolver rename). The scope question is unanswered | Operator answer; reg04 nodes pass |
| FRZ-REG-05 | NOT DETERMINABLE | NOT DETERMINABLE (E) | ECS-S5-27 builder and closure record; compat_x pins | The stale anchor behind the red nodes is refreshed: the five A4-027 sites and the C01 site match their lines at S (`build_campaign_b_closure.py`, commit `32b1045e02`). The finding text still cites the old lines `:23`, `:17`, `:17` (builder `:1250`, `CAMPAIGN_B_CLOSURE.jsonl`): stale prose, not the anchor tuple. Inventory counters were re-pinned at `fca028eaa`; 78 files under `intergrax`, `applications` and `agents` changed after f8085e40 | s5_27, compat_x, config_x, state_x, P3 runs green at M3 |
| FRZ-REG-06 | FAIL | WOULD PASS, conditional (E) | section 2 | No two-outcome observation for the S code; cause not established | node in M3 runs, one outcome, no new occurrence |
| FRZ-REG-07 | NOT DETERMINABLE | NOT DETERMINABLE (E) | run index addendum 5 (branch `afs-w7-05-p104-reg07-delta-run`) | That clean-checkout delta run covers 200 files at 9d91c812 and does not carry to S, whose product tree differs. Changed `test_*.py` files since `026479a835` number 283 at S (85 since 9d91c812) | clean-checkout delta run at M3 with manifest, reds classified, `npsc5f` identity node included |
| FRZ-REG-08 | PASS (architecture part) | untouched: classification gates unchanged | `qual_x` P4 against both deltas | No mapped change | P4 nodes pass |
| FRZ-REG-09 | NOT DETERMINABLE | NOT DETERMINABLE (O) | OD-AF-41 ruling 1, gates named in the verdict | Operator answer unchanged: none | Operator answer |
| FRZ-REG-10 | PASS | WOULD PASS | `_p5_freeze_selection_catalog.py` | Catalog unchanged; one referenced file changed (`test_ebh_2a_public_contract_boundary_gate.py`, line 22), still present | P5 assembly file passes |

The delta disturbs these recorded results: REG-05 (`build_campaign_b_closure.py`, `applications/lab_application/serving/fastapi_router.py`, `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`), REG-06 (the spawn helper), REG-07 (the delta file set), REG-10 (the EBH-2A gate file).

## 4. Fingerprint pins the rows depend on

- `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py` (pins measured at `fca028eaa`): REG-05, REG-07.
- `tests/qualification/roadmap_replay_x` production delta records, among them `_afs_w7_05_final_pkg_prod_delta.py:350` (names the old redrive bindings path), `_afs_w2_09_prod_delta.py`, `_w06_eqo_prod_delta.py`, and `tests/qualification/tenant_x/_r1_silent_substitution.py`: REG-07 (reds in a delta run until moved after the pin). Not counted against any row here.

## 5. Limits

- Not a verdict. Generated manifests, the manifest README, the held-path freeze file and the ladder are not counted.
- No test or script of the suites was run at S; the s5_27 anchor check was a read of the anchored lines.
- "Unchanged" rests on git path lists and, for events and correlation, on a text search of the product diff up to f8085e40; the changed files of `f8085e40..S` were sampled, not all read.
- Open Operator points (REG-04, REG-09) are named, not rated around.
