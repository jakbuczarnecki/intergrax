# WP-H row verdicts at M3 ef79ae447d (BND, CMP, CTR, TYP)

Item AFS-W7-05-P288. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Independent row auditor of package WP-H, same auditor as in the earlier rounds. No implementation, no repair.

M3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8` (OD-AF-78), G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`. Records read at
`development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`; product code and tests read and run with the tree at M3.

## Evidence sources and carry-forward

| Key | Source | Tested SHA | Carry-forward proof |
| --- | --- | --- | --- |
| CI | `ci full` run 51918289595, success, 16 of 16 non-skipped jobs (FCS T3 record). No JUnit artifact: a node is shown only through the job that ran its directory with `-m "gate and not no_ci"`. Every CI-cited file below carries the `gate` mark; `tests/unit/architecture` runs in shard `governance-quality`, `tests/unit/runtime/architecture` in shard `runtime`. | `b7606d2721b5095e81065c438832e1b0c5aab532` | `git diff --stat b7606d2721 ef79ae447d -- . ':!docs'` gives one file, `tests/qualification/ebh_7/_constants.py`; no gate cited here reads it. Changed documents: equivalence confirmation of `AFS_W4_04_FCS_T3_RECORD.md`. |
| R1 | Own run: 11 files of `tests/qualification/compat_x`, `pdc_x/d8/test_d8_versioning_and_durable_store.py`, `ebh_6/test_ebh_6_q2d2_dual_path.py`, one process. 281 passed, 0 failed, 0 skipped. | M3 | none needed. No usable run existed at M3: no CI workflow runs `compat_x` or `pdc_x`, `ci full` does not run `ebh_6` (the dispatch-only EBH-7 L3 profile runs selected `ebh_6` nodes), and the earlier local runs are bound to older SHAs. |
| R2 | Own run: `pdc_x/d4/test_d4_public_api_manifest.py`, `pdc_x/d3/test_d3_r022_capability_flags.py`, `test_d3_r006_r015_fail_closed.py`, `test_d3_r009_refusal.py`. 113 passed, 5 skipped (optional extras `llm-anthropic`, `llm-langchain-ollama`; the source gate in the same files covers those adapters). | M3 | none needed |
| RD | Reading of the repaired paths. The rulings of the confirm read at `14db7353cbb8aa74cf25cd76210d3f368e660809` were re-checked against the M3 diff. | M3 | `git diff --stat 14db7353 ef79ae447d` over the 140 product paths named for FRZ-CTR in OD-AF-57 K1 and K2 and OD-AF-66 gives 11 files, 11 insertions, 54 deletions: import path changes, `jql` renamed to `query` on the issue tracker port and its clients, removal of compatibility aliases and shims. No new binding. The `contracts` packages changed in the same range add only `SearchHit.domain()` and the same neutral renames. |

Run environment of R1 and R2: original Windows environment, Python 3.12, the repository virtual environment with `uv.lock`
identical to M3, no xdist, `-p no:randomly`. `check_arch_freeze_manifest_drift.py check --root .` at M3: exit 0.

Paths: `ua/` = `tests/unit/architecture/`, `ura/` = `tests/unit/runtime/architecture/`, `cx/` =
`tests/qualification/compat_x/test_compat_x_`.

## Verdicts

| Row | Verdict | Class | Evidence (source key, path) | Carry-forward | Closing action |
| --- | --- | --- | --- | --- | --- |
| FRZ-BND-01 | PASS | - | `docs/project/architecture/PLATFORM_FOUNDATION.md:297` (Dependency Direction, read at M3); CI `ura/test_hardening_3_layer_boundary_gate.py:55` | CI | none |
| FRZ-BND-02 | PASS | - | same section; CI `ura/test_hardening_3_layer_boundary_gate.py:72` (negative control), `ua/test_bnd03_tier0_upward_edges_gate.py:132,157` | CI | none |
| FRZ-BND-03 | PASS | - | scope as ruled by OD-AF-28 R5; CI `ua/test_bnd03_tier0_upward_edges_gate.py:117,132,157,263`, `ua/test_bnd03b_product_manifest_registry_gate.py:53` | CI | none |
| FRZ-BND-04 | PASS | - | CI `ua/test_wa_integrations_shared_leakage.py:57`, `ua/test_ebh_2a_public_contract_boundary_gate.py:48,67,106`; exception pointer OD-AF-38 r2 | CI | none |
| FRZ-BND-05 | PASS | - | CI `ua/test_rw_bnd05_provider_switch_gate.py:161` and its negative control, `ua/test_rw_gates_construction_ownership.py`, `ua/test_rw_bnd05_runtime_context_construction.py` | CI | none |
| FRZ-BND-06 | PASS | - | CI `ua/test_rw_gates_transport_semantics.py:384,463,540`, `ura/test_harness_w5_typed_observability_transport_gate.py`; MCP-SERVER-X limitation under OD-AF-38 r3 | CI | none |
| FRZ-CMP-01 | PASS | - | R1 `cx/inventory_gates.py:105,207` | at M3 | none |
| FRZ-CMP-02 | PASS | - | R1 `cx/persisted_r2_final_gates.py:119`, `cx/versioning_r1_gates.py:83` | at M3 | none |
| FRZ-CMP-03 | PASS | - | R1 `cx/persisted_r2_r1_gates.py:44`, `cx/persisted_r2_p0_gates.py:139`, `cx/persisted_schema_reconciliation.py:61`, `tests/qualification/pdc_x/d8/test_d8_versioning_and_durable_store.py:40,52`. PDC-D5-R002 outside the row by OD-AF-41 ruling 2 | at M3 | none |
| FRZ-CMP-04 | PASS | - | R1 `cx/event_evolution_r3_p0_gates.py:144,192` | at M3 | none |
| FRZ-CMP-05 | PASS | - | R1 `cx/plugin_provider_r4_gates.py:112,329` | at M3 | none |
| FRZ-CMP-06 | PASS | - | R1 `cx/persisted_r2_final_gates.py:128`, `cx/persisted_schema_reconciliation.py:61` | at M3 | none |
| FRZ-CMP-07 | PASS | - | R1 `cx/deprecation_r5_p0_gates.py:182` | at M3 | none |
| FRZ-CMP-08 | PASS | - | R1 `cx/inventory_gates.py:200`, `cx/deprecation_r5_shim_reconciliation_pure.py:27`. The heuristic hit on `intergrax/integrations/contracts/document_parser.py` (`translate_audio`) is accepted by name: OD-AF-64 point 10, ratified by OD-AF-67 (precedent OD-AF-49 point 4) | at M3 | none |
| FRZ-CTR-01 | PASS | - | CI `ua/test_ebh_2a_public_contract_boundary_gate.py:48`; R2 D3-R006, R009, R022 files; RD: causes K2 (media loaders call concrete providers) and the later web search, redrive, document loader and log search bindings are closed | CI, at M3, RD | none |
| FRZ-CTR-02 | PASS | - | RD: causes K1 and K2 and the vendor bindings found at G2 `f8085e40` (web search, redrive, Docling types, KV durability, scaling and capacity, metrics query language, log search) are closed. CI `ua/test_ebh_2i_final_rescan_gate.py:56` | RD, CI | none |
| FRZ-CTR-03 | PASS | - | CI `ua/test_rw_ctr03_pseudo_contract_dicts.py:128,145`; opaque exception list OD-AF-28 R7 | CI | none |
| FRZ-CTR-04 | PASS | - | Row scope is the acceptance matrix (lines 738-747), OD-AF-64 point 5, ratified by OD-AF-67. Public API manifest test replayed green (R2). `Tier2Agent` and `RoutableTier2Agent` documented, `docs/project/architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md:213-218` (A4-014). A4-012 (EBH-2A..2D) is closed by the recorded disposition at `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:408` (owned by the `EBH-2*` group), not by a separate dossier document; `continuation/W5_STATEMENT_HUNK_MAP.md` lists it as fixed. Manifest drift check exit 0 | at M3 | none |
| FRZ-CTR-05 | PASS | - | Judgement under OD-AF-28 R8 with the rubric of the audit at `9d91c812` (section 7.2). Ports added since then (`MediaDownloader`, `MediaTranscriber`, `DocumentParserSettings`, `LogSearchBackend`, `SearchClientIntegration`, `WebSearchProviderSource`) each act on one subject, read at M3 | judgement renewed at M3 | none |
| FRZ-CTR-06 | PASS | - | RD: cause K1 (redrive declarations bound to concrete tool providers) and the vendor vocabulary in contracts are closed; product names in docstrings and selectable identities beside a neutral path are not failures. CI `ua/test_ebh_2i_final_rescan_gate.py:56` (reads module-level imports only) | RD, CI | none |
| FRZ-TYP-01 | PASS | - | R1 `tests/qualification/ebh_6/test_ebh_6_q2d2_dual_path.py:33-48`; CI `ua/test_rw_typ_ratchet_baseline_unchanged_passes.py:16` | at M3, CI | none |
| FRZ-TYP-02 | PASS | - | CI `ua/test_rw_typ_ratchet_new_any_fails.py:18`, `ua/test_afs_w3_16_typ_ratchet_no_headroom.py:57`; ceiling accepted by OD-AF-41 ruling 9 | CI | none |
| FRZ-TYP-03 | PASS | - | scope per DP-36 and OD-AF-11; CI `ua/test_rw_typ_ratchet_new_object_fails.py:19` | CI | none |
| FRZ-TYP-04 | PASS | - | refusal guards listed under OD-AF-28 R15; CI typing ratchet and `ua/test_ebh_2i_final_rescan_gate.py:56` | CI | none |
| FRZ-TYP-05 | PASS | - | CI `ua/test_rw_typ05_string_dispatch_reduction.py:106,164`, `ua/test_afs_w2_04_typ_baseline_consumed.py:40`; baseline accepted by OD-AF-28 R16 | CI | none |
| FRZ-TYP-06 | PASS | - | CI `ua/test_typ06_type_ignore_cast_ratchet.py:94`; ceilings on the OD-AF-11 surface | CI | none |

## Counters

| Family | PASS | EXCLUDED | RESIDUAL | FAIL | NOT DETERMINABLE |
| --- | --- | --- | --- | --- | --- |
| BND | 6 | 0 | 0 | 0 | 0 |
| CMP | 8 | 0 | 0 | 0 | 0 |
| CTR | 6 | 0 | 0 | 0 | 0 |
| TYP | 6 | 0 | 0 | 0 | 0 |
| Total | 26 | 0 | 0 | 0 | 0 |

## G-24 (item level of AFS-W7-07, not a row): NOT DETERMINABLE, class E

- What the analysis is: reds that appear only when `tests/qualification/compat_x` runs together with other tests, caused by
  run-order pollution of a global registry. Recorded in `KNOWN_RED_REGISTER.md` (KR-15, FIXED, and the G-24 note),
  `PDC_DEBT_REGISTER.md` (W-04, Z-D1) and `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` (separate runs do not prove order
  independence).
- What holds at M3: the inventory is measured in a defined clean registry state, and
  `cx/registry_state_determinism.py` (including a polluted process registry) passes in R1.
- What is not shown: one single-process run of the whole of `compat_x` together with `tests/contract/core` at M3. It was
  not made (`AFS_G2_01_CANDIDATE_GATES_RECORD.md`: not done; DF-208: open). This audit did not make it: it covers two test
  areas and more than the row-cited files.
- Existing evidence checked, none found. `ci full` 51918289595 at `b7606d2721`: no job runs `compat_x`;
  `tests/contract/core` runs only in job `platform-plugin-windows-e2e`, without `compat_x`. No `workflow_dispatch` profile
  or other workflow runs both directories (EBH-7 L3 and the `pt_*` profiles do not run either one).
- Single closing action (Operator heavy mode), at M3:
  `IGX_OPERATOR_HEAVY_TESTS=1 uv run pytest tests/qualification/compat_x tests/contract/core`, then record the run
  identifier beside KR-15.

## Red at M3 outside the row evidence: `compat_x/test_compat_x_rp4_pin_negatives.py`

- Raised by the WP-I auditor. The file was not in R1: R1 ran 11 of the 27 `compat_x` test files. No row cites it.
- Reproduced at M3, that file alone, environment synced with `--extra dev-ci` only (no provider extras), no xdist:
  4 failed, 4 passed.
- One cause: 8 of 354 pinned exclusion ids of `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json` (measured at
  `fca028ea`) carry old line numbers, in `uaep_step_bridge.py`, `tool_loop.py` and `tool_planning_service.py`. The same
  call text is in the M3 inventory at the shifted lines. The DEBT-03 removals `088c969ddf` and `8d5b8a6c83` changed these
  files after the pin; both are ancestors of G2.
- Class: test defect (stale line-based pins). Not a product defect, not environment.
- `known_red_register.v1.json` has no entry naming this file. KR-15 lists the `compat_x` directory, but it is FIXED with a
  measured count of 0 and concerns order-dependent reds; it does not cover this deterministic red.
- `ci full` 51918289595 did not run it: the file is marked `unit`, and no CI job collects `tests/qualification/compat_x`.
- Expected, not run: `test_compat_x_pdc_x_p7_repin_delta.py::test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone`
  asks the same presence question and should be red for the same ids. 15 `compat_x` test files have no run of this
  auditor at M3.
- Effect on the CMP rows: none. CMP 8 of 8 stays PASS. The sites are still found and classified with the same reason; the
  cited inventory, persisted schema, versioning, event, provider and deprecation gates are green in R1.
- Effect on G-24: the combined run named above would now also show this red, which is not an order effect.

## Owed by the Operator

- No row decision is owed.
- G-24: either approve the single run named above, or rule that AFS-W7-07 accepts the clean-state mechanism instead.

## Limits

- CI evidence has job-level granularity only.
- FRZ-CTR-01, 02, 06 and BND-06 rest partly on auditor reading; the gates do not cover every binding form.
- `SearchClientIntegration.client()` and `WebSearchProviderSource.web_search_provider()` in `intergrax/integrations/contracts`
  return `object`. They are outside the FRZ-TYP surface of DP-36 and OD-AF-11 and are not counted.
- The `igx_goal test-record` of R1 was refused (stale lease of the sub-agent); the JUnit files are kept locally.

## Findings for the deferred register

One: the stale line-based exclusion pins in `repin_pdc_x_p7_delta.json` (section above), test defect, unregistered.
