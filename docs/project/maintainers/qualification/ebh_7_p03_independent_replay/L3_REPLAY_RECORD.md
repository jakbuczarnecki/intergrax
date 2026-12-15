# EBH-7 — L3 replay record

## Current roles (final B6 evidence reconciliation)

| Field | Value |
| --- | --- |
| EBH7_CLOSURE_IMPLEMENTATION_SHA | `d4937889fc0b07515649dbdddf602df2a4415489` (pre-B6 terminal closure — lineage) |
| EBH7_B6_CORRECTIVE_IMPLEMENTATION_SHA | `8afff322cb2525f0106c2bbccf2d44f682d3e0df` |
| EBH7_B5_TEST_EXECUTION_SHA (historical) | `4eb7eb1a89f82215d5356aa7d000198e432777b0` — 195 passed; `tests/qualification/ebh_7/` shadowed (F10-P03-PROFILE-SHADOW) |
| TEST_EXECUTION_SHA | `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3` (AFS-W3-22-P3 requalification re-pin: `development` commit after the last product, test and classifier change; replay PENDING) |
| Previous TEST_EXECUTION_SHA, AFS-W3-22-P3 re-pin (historical) | `c8a23ad9edbd186088d5b327c199b8bb560aec48`; replay run `49549403947` PASS (kept as history; superseded by the new pin) |
| Previous TEST_EXECUTION_SHA, AFS-W3-22-P3 re-pin (historical) | `6751dafefa564812cd8720680385490ee3d5c224`; run `49533191999` FAILED: failed at B5-F02 executable tree identity; pytest not executed; #2086 changed tests/unit/qualification/test_eder_p27_register_edits.py between S and the replay head (kept as history) |
| Previous TEST_EXECUTION_SHA, AFS-W3-22-P3 re-pin (historical) | `2c8ca926322d26e90dcb1ee182f535d3bb7e800b`; run `49525869595` FAILED: 2 failed / 754 passed / 9 skipped; EBH7_MECHANISM_UNIQUE_COUNT 239 vs registry 240 in assert_ebh7_mechanism_registry_integrity, fixed by #2084 (6751dafef) (kept as history) |
| Previous TEST_EXECUTION_SHA, P7 re-pin (historical) | `d39a520dda965981a38f8e1a90ec5135ea5d508e`; replay run `43738431866`: 2 failed, 720 passed, 9 skipped in 149.26s (kept as history) |
| EVIDENCE_PUBLICATION_SHA | `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3` (= TEST_EXECUTION_SHA; see SHA ladder) |
| Previous TEST_EXECUTION_SHA, P6 re-pin (historical) | `146e7acf1434fffdf74ef6a2e91fffc10fd7b1ec`; replay run `43576897070`: 6 failed / 619 passed / 9 skipped (kept as history) |
| Previous TEST_EXECUTION_SHA (historical) | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` (= `EBH7_B6_FINAL_RECONCILIATION_IMPLEMENTATION_SHA`: strict JUnit metadata + skip disposition register; qualification tooling/tests only) |
| INDEPENDENT_ACCEPTANCE_BASELINE_SHA | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` (independently accepted tree; the re-pinned tree is not independently accepted) |
| Profile | MANIFEST `pytest_profile` — full `tests/qualification/ebh_7/` + F10 regression nodes (unchanged; new gates are picked up by the directory argument) |
| **Re-pin L3 replay (current)** | **PENDING - not dispatched; no result is claimed.** TEST = EVIDENCE `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3`. Dispatch: `gh workflow run unit-tests.yml --ref development -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3 -f ebh7_evidence_publication_sha=35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3`. |
| Re-pin L3 replay at `c8a23ad9e` (historical, superseded as current) | **PASS.** GHA run `49549403947` @ `540e7c50e5583e517553d113e751054807c972ce` (TEST = EVIDENCE `c8a23ad9edbd186088d5b327c199b8bb560aec48`; job `ebh7-p03-l3-qualification` succeeded): JUnit **765** tests = **756 passed / 9 skipped / 0 failed / 0 errors / 0 xfailed**, pytest exit 0 (`756 passed, 9 skipped, 1 warning in 214.82s`); F10 attestation **PASS (71 nodes, 0 problems)**; skip disposition **PASS (9/9)**; strict JUnit metadata PASS; artifact `ebh7-p03-l3-c8a23ad9edbd186088d5b327c199b8bb560aec48`. Details: [`EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md`](EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md). |
| Re-pin L3 replay at `6751dafef` (historical, superseded as current) | **FAILED - not a B6 PASS, not evidence of a green L3.** GHA run `49533191999` FAILED: failed at B5-F02 executable tree identity; pytest not executed; #2086 changed tests/unit/qualification/test_eder_p27_register_edits.py between S and the replay head (TEST = EVIDENCE `6751dafefa564812cd8720680385490ee3d5c224`). |
| Re-pin L3 replay at `2c8ca9263` (historical, superseded as current) | **FAILED - not a B6 PASS, not evidence of a green L3.** GHA run `49525869595` FAILED: 2 failed / 754 passed / 9 skipped; EBH7_MECHANISM_UNIQUE_COUNT 239 vs registry 240 in assert_ebh7_mechanism_registry_integrity, fixed by #2084 (6751dafef) (TEST = EVIDENCE `2c8ca926322d26e90dcb1ee182f535d3bb7e800b`). |
| Re-pin L3 replay at `d39a520dd` (historical, superseded as current) | **FAILED — not a B6 PASS, not evidence of a green L3.** GHA run `43738431866` @ `8115de877249e9a4a62d1c2390513690bc082cd2` (TEST = EVIDENCE `d39a520dda965981a38f8e1a90ec5135ea5d508e`): pytest `2 failed / 720 passed / 9 skipped`; strict JUnit summary FAIL (duplicate testcase), so `meta.txt` carries `junit_*` = `unknown`; F10 attestation PASS (70 nodes, 0 problems); skip disposition FAIL (not produced). The two failures are test defects fixed by T-IGX-041-Q (PR #593). No re-run and no new pin (Operator condition, `DELEGATION-PDC-LOOP2`). Details and artifact SHA-256 values: [`EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md`](EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md). |
| Previous L3 replay (historical, superseded as current) | GHA run `41238620036` @ `73965c2eb3533dfb11ba5c57697316377f956bdd` (TEST `dc18e36d9`, EVIDENCE `f30a90a14`): JUnit **634** tests = **625 passed / 9 skipped / 0 failed / 0 errors / 0 xfailed**, exit 0; F10 attestation **PASS (56 nodes, 0 problems)**; skip disposition **PASS (9/9)**; strict JUnit metadata PASS — [`EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md`](EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md) |
| Skip dispositions | Nine individual `N/A — WITH EVIDENCE` records — [`EBH_7_SKIP_DISPOSITION_REGISTER.md`](EBH_7_SKIP_DISPOSITION_REGISTER.md); verified against the real JUnit by the workflow (`skip-disposition.json`) |

## Historical provenance (do not cite as current)

| Item | Value |
| --- | --- |
| B6-F10 certification TEST (historical) | `496016c0cf6cc5cf1f9a29d885677605dd0415d3` (B6-F10 computed certification + F10-derived fixes) |
| First B6-F10 GHA replay (superseded) | run `41227765200` @ `c1dc4f838d172d7624ecdec306854ab652f4a348` (TEST `74e2191dd`): 579 passed / 3 failed / 8 skipped; F10 attestation PASS — failures were clean-checkout defects (F10-P03-DIRTY-TREE) |
| B6-F10 certification GHA replay (historical) | run `41231430749` @ `e6ff57b13848f70c964ab141cba5bd89b50e8315` (TEST `496016c0c`): JUnit **590** tests = **581 passed / 9 skipped / 0 failed**; F10 attestation PASS (56 nodes, 0 problems). Metadata defect: `meta.txt` `junit_tests=0` (parser misread root `<testsuites>`) and `f07_log_lines=0` printed twice — corrected by the strict parser at TEST `dc18e36d9`. Accepted as historical evidence of the F10 certification; superseded as the current replay |
| Local pre-publication runs (historical, Windows) | replay HEAD `6558d396607bb3cc58c39c0a64435d23545ed0fe`: 575 passed / 8 skipped; replay HEAD `e6ff57b13848f70c964ab141cba5bd89b50e8315`: 582 passed / 8 skipped / 0 failed; log `.tmp/session/ebh7-f10-cert/l2-profile-C.log` (local only, not replayable evidence) |

**Semantic @ previous replay tree (`dc18e36d9`; the re-pin replay failed and is not a B6 PASS):** RPL **56/56 QUALIFIED**; dual-slug **28/28**; TEN **26 EXACT / 0 OPEN**; XDM **34 EXACT / 0 OPEN**; G01–G09 **0 OPEN_FINDING**.

Matrix: [`EBH_7_CLOSURE_EVIDENCE_AUDIT_MATRIX.md`](EBH_7_CLOSURE_EVIDENCE_AUDIT_MATRIX.md) · [`B6_EVIDENCE_CONSISTENCY_MATRIX.md`](B6_EVIDENCE_CONSISTENCY_MATRIX.md).
