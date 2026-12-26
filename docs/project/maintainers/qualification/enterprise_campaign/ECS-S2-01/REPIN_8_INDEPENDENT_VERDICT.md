# ECS-S2-01 independent verdict at candidate `21aba1987b` (including re-pin RP8)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S2-01 (rules 1.8a, 1.8b).
- Verified revision: `21aba1987bf2f2e6d4b4dd65bc62e956452e6183`, branch `ecs-s2-01-v`.
- Verifier: independent; wrote none of the change or its records. Only this file is added.

## Verdict

**NOT ACCEPTED.** Clause 1 is not met as worded: the record holds 28 added and 2 removed members, the Acceptance names
24 and 2. Clauses 2 and 3 are met. Re-pin RP8 is correct.

| Clause | Result |
|---|---|
| 1. Recorded delta equals the reviewed member list | **NOT MET** (28 / 2 recorded, 24 / 2 required) |
| 2. Classifier logic unchanged from the baseline | **MET** |
| 3. Each negative control fails the gate | **MET** |
| 4. COMPAT-X gates exit 0 | **MET** for the 8 files run by me; the others not run by me |
| Re-pin RP8 (`81622da153`) | **CORRECT** |

## Clause 1: membership (NOT MET)

Own script: `production_shim_set_delta()` against the historical pin, then subtraction of the EC-02 accepted basis
(`ec_acceleration_03_4dc76c0e/COMPAT_EXACT_DELTA.json`).

- Live delta against `0612c2a7`: 57 added, 3 removed; set-equal to the accepted fixture.
- Live delta beyond the basis: 28 added, 2 removed; set-equal to `r10_membership` plus `later_membership` of the
  ECS-S2-01 record. No duplicate, no unrecorded and no missing member.
- The 24 / 2 of the Acceptance text are all present with the stated attribution: original 3 / 1, T-IGX-236-A 2 / 1,
  AFS-W3-22 KR-15 5 / 0, AFS-W3G-09 2 / 0, AFS-W3-22-P19 12 / 0.
- Four further added members are recorded that the Acceptance text does not name:

| Member (under `intergrax/`) | Record section | Operator record found |
|---|---|---|
| `runtime/execution/budget/call_bound.py` | AFS-W3-22-P27 | Operator decision 2026-12-14 (P27 record) |
| `runtime/execution/worker_recovery_governed_fulfillment_composition.py` | AFS-W7-05-COMPAT-REPIN | OD-AF-49 point 4 |
| `tools/core/run_tenant_handler.py` | AFS-W7-05-COMPAT-REPIN | OD-AF-49 point 4 |
| `integrations/contracts/document_parser.py` | AFS-W7-05-P126 | OD-AF-64 point 10, ratified by OD-AF-67 |

No member is unexplained. The gap is between the specification wording and the record. Closing it needs an amendment of
the Acceptance member list (Operator-tier file, a requirement change); no code, pin or record edit closes it.

## Clause 2: classifier (MET)

Baseline `c44eadcab` (`classifier_source.baseline_revision`). `git rev-parse <rev>:<path>` at the baseline and at HEAD,
plus `git hash-object` of the working files:

- identical: `_compat_x_ast_signals.py` `2047e4f7`, `_compat_x_classifiers.py` `f5048034`, `_compat_x_discovery.py`
  `8d3c5e93`, `_compat_x_shim_authority.py` `275c735f`;
- `_compat_x_closed_world.py` `8c2464c9` to `2165a102`. The only commit since the baseline is `b7b6dce705`. The diff
  adds the relocated application roots and the `python_files` walk, removes one unused local and reformats three
  expressions.
- `_compat_x_types.py` and `testing_support/relocated_application_modules.py` also changed only in `b7b6dce705`.

## Clause 3: negative controls (MET)

The test file passed (12 tests). Its seeded controls call the real `shim_reconciliation_gate_violations` with the real
accepted fixture, but inject the change after discovery. I therefore repeated the three controls with real files in a
`git archive` copy of HEAD under `.tmp/`, calling the gate without arguments:

| Probe | `compat.shim` count | Gate result |
|---|---|---|
| none | 528 | 0 violations |
| new file `runtime/zz_probe_extra_adapter.py` | 529 | unexpected added path, named |
| retained historical module `applications/_shared/acp_session_host_wiring.py` deleted | 527 | removed path, named |
| both (same count) | 528 | both violations, both named |

## Clause 4: COMPAT-X gates

Run by me at HEAD, `uv run --no-sync pytest <file> -q`, one process per file, at most three at once, logs in
`.tmp/session/s2-01-v/`:

| File (`tests/qualification/compat_x/`) | Exit | Passed |
|---|---|---|
| `test_ec04_compat_exact_delta_negative_controls.py` | 0 | 12 |
| `test_compat_x_pdc_x_p7_repin_delta.py` | 0 | 26 |
| `test_compat_x_event_evolution_r3_r1_gates.py` | 0 | 49 |
| `test_compat_x_rp4_pin_negatives.py` | 0 | 8 |
| `test_compat_x_versioning_r1_r3_identity_gates.py` | 0 | 6 |
| `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py` | 0 | 13 |
| `test_compat_x_event_evolution_f35_security_audit_trail_site.py` | 0 | 7 |
| `test_compat_x_event_evolution_stage_lifecycle_site.py` | 0 | 6 |

The last two files read the changed reconciliation constants, so I added them to the six of the brief.

A first start of the six files with `-p no:cacheprovider` ran no test (exit 4, `Unknown config option: cache_dir`);
it was my invocation error and the runs above replace it.

**Not run by me:** the other COMPAT-X files. The orchestrator reports them green at `e47e9359c8` (22 files). The diff
`e47e9359c8..21aba1987b` under `tests/`, fixtures and product code is: the P7 fixture, the reconciliation constants, two
known groups in the P7 test, and two added lines in `runtime/long_running/partial_results.py`. The files that import a
changed test module are among those I ran (the eight above). The product change adds no inventory candidate (recomputed below); an
effect on a gate that scans product source by other means is not expected, but I did not prove it by a run.

## Re-pin RP8 (CORRECT)

I built the closed-world inventory at `fca028eaa1` (from a `git archive` copy) and at HEAD and compared id by id.

- The old tree reproduces the previous pins (7643 / 7642 / 5510 / 2133 / 2036, fingerprint `d8c5c8a5...`).
- HEAD gives raw 7640, remainder 7639, exclusions 5507, surfaces 2133, legacy-projected 2036, fingerprint
  `9f3d067b38085bfa37d48e3706012b3d13d1325b9e3a3f7c98970942b4b7a5b6`, no unclassified candidate. All equal the new pins.
- Stable candidates: 4 public exports removed, 1 added, no other change; surfaces unchanged.
- Causes: `FanOutExecutorContractError`, `build_contract_registry` (renamed to `build_contract_registry_snapshot`) and
  `LiveCapabilityHandlerProtocolV1` by `8d5b8a6c83`; `hard_marketplace_tenant_isolation` by `9d0e184a1d`. None of the
  removed names remains in `intergrax/`, `agents/` or `applications/`. The groups `G-8d5b8a6c8` and `G-9d0e184a1` match.
- 16 wire ids moved by line. For each, the call at the old and the new line has the same syntax tree, and the file was
  changed by `8d5b8a6c83`, `088c969ddf`, `c7a7fffc04` or (`partial_results.py`, integration branch only) `ea7018d1f7`
  and later repairs.
- The test diff changes the measured revision, the pinned values and the known group set only. No assertion, tolerance,
  negative control or membership list changed.

## Findings

| # | Severity | Finding |
|---|---|---|
| V-1 | High (blocks clause 1) | Record 28 / 2 against Acceptance 24 / 2; see clause 1. |
| V-2 | Medium | `document_parser.py` is still marked `PENDING OPERATOR DECISION` in the shim fixture and in `EVIDENCE.md`, although OD-AF-64 point 10 (ratified, OD-AF-67) records its acceptance by name. `DF-202` also still says the acceptance is awaited. The record owner should reconcile these. No independent TRANSLATION_ONLY confirmation of this path exists, and I give none. |
| V-3 | Low | `COMPAT_EXACT_DELTA.json` `counts` and `measured_at_sha` are stale (41 / 3, 12 / 2, 512 candidates; live 57 / 3, 28 / 2, 528). The membership table and the acceptance table of `EVIDENCE.md` still say twelve added. No gate reads the counts. |
| V-4 | Low (not introduced by RP8) | The exclusion id delta of `repin_pdc_x_p7_delta.json` is not id-exact against the baseline `05549f9`: 60 current ids and 63 vanished ids are unlisted, and 3 `removed_exclusion_ids` never existed in the baseline. All pair up as line-only moves by module, call and ordinal (8 of the unlisted new ids arose in the RP8 window). Counts balance (355 - 173 = 182). The candidate id delta (313 / 29) is exact and reconstructs HEAD. |

The `translate_audio` decision affects no RP8 counter. For clause 1 it is one of the four members beyond 24 / 2: an
accepted decision does not by itself bring that member into the Acceptance list, and removing it alone would not make
the clause met.
