# Preparation read at the candidate head of repair package 2 (not a verdict)

Item AFS-W7-05-P164, package WP-I (DEBT, REL), 17 rows.
`S` = `f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, pull request 2317, open, not pinned).
This read counts for nothing until a verdict at a pinned M3.

No G2 preparation read by this auditor exists at `f8085e40`. "Last recorded result" below is the result made at
`9d91c8120c83b6de36e1d7f164f78e351ee97002` (verdict file, legs 1 to 3). The delta read is therefore
`9d91c812..f8085e40` (earlier repair package) plus `f8085e40..S` (package 2).

Method: `git diff`, `git show`, `git grep` on the objects; the compatibility seam checker, the debt register check and
`eder_freeze_counters.py --check` run on an export of `S` under `.tmp/`. No test was run. CI at `S` was not used.

## Point 2: row rated FAIL (FRZ-DEBT-03)

Prep result at `S`: **WOULD FAIL**, MEDIUM. Both facts are in product code under `intergrax/` (held path).

| Row | Fact | Still true at S | File and line | Smallest closing action | Held path |
|---|---|---|---|---|---|
| FRZ-DEBT-03 | F1 `DEBT03-UNRATIFIED-BUNDLE-SHIMS`: the inventory of temporary compatibility seams holds 169 entries, 156 of them `bundle.py::create_*` "Compatibility shim" functions; `OD-AF-35` O4 ratifies only about 13 other entries | yes (checker: OK, 169) | `scripts/maintenance/check_compatibility_seam_inventory.py` `SEAM_INVENTORY` (for example line 65, docling bundle) | Operator ratification of the 156 as permanent surfaces, or their removal | yes for removal; ratification is a document |
| FRZ-DEBT-03 | F2 `DEBT03-UNINVENTORIED-SHIMS`: self-declared deprecated or backward-compatible surfaces that are not in the inventory and have no ratification. The checker's patterns do not match their wording, so it passes. New to this file: the fact was already true at `9d91c812` and the earlier verdict did not record it | yes | `intergrax/rag/document_loaders/parsers/docling_converter_factory.py:5,14-15`; `docling_server_parser.py:14-15`; `intergrax/websearch/providers/bing_provider.py:4` (same form in `google_cse_provider.py`, `google_places_provider.py`, `reddit_search_provider.py`); `rag/document_loaders/config/document_loader_config.py:13` | remove them, or add them to the inventory, widen the checker patterns and obtain ratification | yes |

Open dependency: the Operator has not answered the DEBT-03 scope or RESIDUAL question. Nothing is rated around it.

The list is **not complete**: a phrase search of `intergrax/` at `S` finds 42 files with such wording outside the
inventory; only the files named in F2 are claimed as facts (three of them read at module level, the rest by the matched
line), and the other files are unread.

## Point 3: the other 16 rows

| Row | Last recorded result (9d91c812) | Result at S | Places read | Reason | Confirm at M3 |
|---|---|---|---|---|---|
| FRZ-DEBT-01 | PASS | WOULD PASS | register at `S` and `development` (identical); deferred findings on `development` | rows with impact `BLOCKS`: 71 exception accepted, 37 closed, none open. `DF-139` and `DF-140` carry class BLOCKER but are not register rows; no later `DF` row found with that class | register check at M3; state of `DF-139`, `DF-140` |
| FRZ-DEBT-02 | NOT DETERMINABLE (O) | NOT DETERMINABLE (O) | delta path lists; register | untouched: the transitional definition and re-export are not changed; no Operator answer on the O9 exclusion | Operator ruling |
| FRZ-DEBT-04 | NOT DETERMINABLE (P) | NOT DETERMINABLE (P) | `partial_inventory.jsonl` at `S`; decision records on `development` searched for `D6-R024` | `EDER-D-0569` is still the one PARTIAL (counter `ESTABLISHED_NONZERO`); no disposition of `PDC-D6-R024` or `EX-D6-05` found | record that disposition; close `EDER-D-0569` on the B6 re-execution |
| FRZ-DEBT-05 | NOT DETERMINABLE (E) | WOULD PASS, needs run | register; counters; cited exception tests (none changed `9d91c812..S`, none missing) | DEFERRED rows 0; the gap was only test results. One undisposed register row (`EDER-D-0569`, `CONDITIONS`), counted under DEBT-04 | needs run at M3 of every cited test without a gate marker, including `test_ecs_s5_42_p36_wake_row_lease_renewal`, `test_document_store_worker_loop_resilience`, `test_rw_tenant_hosted_session_per_tenant`, `test_gca_strict_serving_trust_admission` |
| FRZ-DEBT-06 | PASS | WOULD PASS | register, counters | 195 rows `N/A-EVIDENCED`, none unevidenced; the LOW citation observation was not re-measured | counters at M3 |
| FRZ-REL-01 | PASS | WOULD PASS, needs run | changed lines of integrations, tools, rag | docling and browser timeout lines are reformatted only; no timeout value changed in the lines read | needs run of the batch_a deadline hierarchy tests at M3 (not gate marked) |
| FRZ-REL-02 | PASS | untouched: `llm_adapters` and `contracts/retry_budget.py` unchanged `9d91c812..S` | diff stat | - | gate run |
| FRZ-REL-03 | PASS | WOULD PASS | redrive modules under `runtime/external_operations`; `distributed` KV contract | the identity check, including `physical_idempotency_key` and the Class B completeness refusal, moved to `redrive_trusted_effect_bindings.py:229-275` and is still called by the authority and dispatch admission; KV durability mechanisms renamed | needs run of redrive binding and KV durability attestation tests at M3 |
| FRZ-REL-04 | PASS | WOULD PASS | `runtime/nexus/tools`, `runtime/execution` changed lines | changes add plugin provenance admission; no cancellation line changed in the lines filtered | cited cancellation tests at M3 |
| FRZ-REL-05 | PASS | WOULD PASS | as REL-03 | contract bindings moved; native cancel declaration not in the changed lines | cited tests at M3 |
| FRZ-REL-06 | PASS | untouched: provider failure typing in `llm_adapters` unchanged | diff stat | - | gate run |
| FRZ-REL-07 | PASS | WOULD PASS | capacity diff; cited probe and FC2 test diffs | scaler symbols renamed; fail-closed assertions kept with new names | needs run of `test_nt_rel_red_first_probes`, `test_fc2_capacity_fail_closed` at M3 |
| FRZ-REL-08 | PASS | WOULD PASS | as REL-07; `production_capacity*wiring`, `scaling_wiring` | the same unqualified-capacity refusal under renamed adapters; queue depth provider is now passed explicitly | same runs; capacity tests at M3 |
| FRZ-REL-09 | PASS | WOULD PASS | `capacity/queue_depth.py`, wiring | the provider argument lost its default; no threshold or refusal line changed in the lines read | backpressure tests at M3 |
| FRZ-REL-10 | PASS | WOULD PASS | as REL-07 | deterministic refusal assertions kept | same runs |
| FRZ-REL-11 | PASS | untouched: throttling handling in `llm_adapters` unchanged; the probe file changed only in scaler names | diff stat, probe diff | - | cited throttling tests at M3 |

Counts of this prep read: WOULD PASS 11 (two of them waiting on a named run), untouched 3, WOULD FAIL 1,
NOT DETERMINABLE 2. Recorded X-1 exclusions: unchanged (6).

Other rows disturbed by the delta, by name only: FRZ-SEC-06, the contract (CTR) and replay (RPL) families, the
vendor-neutrality and integration rows, the documentation rows (generated manifests, canonical documents).

## Fingerprint pins

No result of this package depends on a fingerprint pin under `tests/qualification/`. The pins naming changed files
(`roadmap_replay_x`, `ebh_7`) are not cited by any DEBT or REL reading.

## Limits

- Changed lines were read after filtering imports, or by reliability keywords, for the integration, tool and capacity
  diffs; the files were not read in full. A behaviour change in a line without those words may be unseen.
- Generated manifests, the manifest README, the held-path freeze file and the ladder were not counted.
- No test was run at `S`; every "needs run" is open.
