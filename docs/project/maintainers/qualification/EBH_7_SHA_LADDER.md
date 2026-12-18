# EBH-7 — SHA ladder

| Stage | SHA role | Value |
| --- | --- | --- |
| PLANNING_SHA | Annex + master plan baseline | `5df7018aa71f8107b07531c50507eada2cc76f86` |
| IMPLEMENTATION_SHA | Closure wave | `f913944ff608c97a4a4145aae6c2bbd610004f64` |
| SEMANTIC_CORRECTION_SHA | Fail-closed disposition SSOT | `edebda9d5b2fbd99564d8def50f60fd0d6964a9b` |
| AUTHORIZED_BASELINE_SHA | OD-EBH7-01 entry @ operator approval | `81679e67225f42dfbc1c508516e19488b6fbf453` |
| W1W2_RECON_SHA | Qualification-only correction | `9ecf8666a42320cd65ca9852b1fdbdd8bbfbf805` |
| DISPOSITION_PIN_SHA | SSOT test_execution_evidence pin | `9ecf8666a42320cd65ca9852b1fdbdd8bbfbf805` |
| EBH7_BATCH_AB_START_SHA | Full behavioral execution entry | `195046d46360cb720956cd306b72cda81d8cc3b4` |
| EBH7_BATCH_AB_IMPL_SHA | Batch A/B implementation + pytest evidence | `ab8f958ed8c1846e6a371a2bcba2884e18fe60bb` |
| EBH7_BATCH_C_START_SHA | RPL-H Batch C entry | `da1c29162a7a58a7e56674777bcf9259fd3ded28` |
| EBH7_BATCH_D_START_SHA | TEN/XDM Batch D entry | `4c884dbc509203ec301303388176275a6792bf45` |
| EBH7_BATCH_D_IMPL_SHA | Batch D D1 TEN-03/04/05 EXACT | `54da93b1b3aa1756d10a44834fabb83938092063` |
| EBH7_MASTER_WAVE_SHA | Master completion wave | `ad3e24a20d7d1b341f721ef2427b9c1f65506061` |
| EBH7_GAP_CLOSURE_START_SHA | Gap-closure program entry | `ad3e24a20d7d1b341f721ef2427b9c1f65506061` |
| EBH7_GAP_CLOSURE_IMPLEMENTATION_SHA | Gap-closure final implementation | `8bbda35dd1686b15bd6959b732ade3ba0f268632` |
| EBH7_REMEDIATION_BASELINE_SHA | Independent audit remediation entry @ pushed HEAD | `11b724dd18ba1a7ed5f53a3999dc18af1068391d` |
| EBH7_SEMANTIC_DISPOSITION_SHA | SSOT disposition pin | see `_semantic_disposition_registry.py` |
| EBH7_CLOSURE_IMPLEMENTATION_SHA | Terminal closure — 56/56 RPL @ operator dispositions | `d4937889fc0b07515649dbdddf602df2a4415489` |
| EBH7_B6_CORRECTIVE_IMPLEMENTATION_SHA | Independent B6 F01/F02 + INTERNAL/FIXED sweep | `8afff322cb2525f0106c2bbccf2d44f682d3e0df` |
| EBH7_CLOSURE_G01_G09_IMPLEMENTATION_SHA | Closure evidence audit SSOT + gates | `72619e6c4a4b6cc8b4494f3c31b82dfedc1f0fe9` |
| EBH7_B6_PROOF_STRENGTH_CORRECTION_SHA | B6 F07/F08/F09 RPL-E/F + derived G07/G08 + G09 resolution | `83136ef7be70ff33d0a81b978c154ac8528930a2` |
| EBH7_F07_PROBE_FAILCLOSED_SHA | RPL-E operational probe fail-closed + adversarial gates | `4eb7eb1a89f82215d5356aa7d000198e432777b0` |
| EBH7_B5_TEST_EXECUTION_SHA | B5 L3 replay (195 nodes; ebh_7 directory shadowed) — historical | `4eb7eb1a89f82215d5356aa7d000198e432777b0` |
| EBH7_B5_EVIDENCE_PUBLICATION_SHA | B5 P03 dossier publication — historical | `96069c09c2ca5a7a3a9586db336716c9430ca1d7` |
| EBH7_B6_F10_F11_CORRECTIVE_SHA | B6 F10 (declarative, rejected) + F11 corrective | `687ed0c19bb76411cacb1226016a3b24546b9189` |
| EBH7_B6_F10_CERTIFICATION_START_SHA | Computed C1–C5 certification over closed obligation sets | `ec7500ee98706ec83ada3cbbae1996cba8ef0a0e` |
| EBH7_B6_F10_STATE_FIX_SHA | + SQLite memory load fix (F10-C4-STATE-REG-01) + shadowed-profile coverage | `a803191ad380dfe7faa9cee58f10186d6cbab273` |
| EBH7_B6_F10_FINDINGS_REGISTER_SHA | + F10-derived findings registered with executable resolutions; first B6-F10 GHA replay `41227765200` (3 failed — clean-checkout defects) | `74e2191dd4eaad544b2146f505fe691d459997b3` |
| EBH7_B6_F10_CERTIFICATION_IMPLEMENTATION_SHA | + mechanism census over tracked tree (B6-F10-P03-DIRTY-TREE) | `496016c0cf6cc5cf1f9a29d885677605dd0415d3` |
| EBH7_B6_F10_TEST_EXECUTION_SHA | B6-F10 L3 replay TEST (historical; run `41231430749`) | `496016c0cf6cc5cf1f9a29d885677605dd0415d3` |
| EBH7_B6_F10_EVIDENCE_PUBLICATION_SHA | B6-F10 P03 dossier publication (historical) | `06d46537f5f252dbb395e865a33ce6f2475bf7b1` |
| EBH7_B6_F10_GHA_REPLAY_HEAD_SHA | GHA L3 run `41231430749` checkout (historical: 581 passed / 9 skipped / 0 failed; F10 attestation PASS; `meta.txt` `junit_tests=0` metadata defect) | `e6ff57b13848f70c964ab141cba5bd89b50e8315` |
| EBH7_B6_FINAL_RECONCILIATION_IMPLEMENTATION_SHA | Strict JUnit metadata parser + per-node skip disposition register + L3 skip verification (tooling/tests only; no production semantics) | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` |
| EBH7_PREVIOUS_TEST_EXECUTION_SHA | Final reconciliation L3 replay TEST (historical; run `41238620036`); equals `EBH7_B6_FINAL_RECONCILIATION_IMPLEMENTATION_SHA` | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` |
| EBH7_PREVIOUS_EVIDENCE_PUBLICATION_SHA | Final reconciliation P03 dossier publication (historical) | `f30a90a14910afe8583081cab3b2e39480988c17` |
| EBH7_P6_REPIN_TEST_EXECUTION_SHA (historical) | PDC-X P6 re-pin (T-IGX-036-W) pin; its replay, run `43576897070`, ended 6 failed / 619 passed / 9 skipped (kept as history) | `146e7acf1434fffdf74ef6a2e91fffc10fd7b1ec` |
| TEST_EXECUTION_SHA | AFS-W4-01-R1 re-pin to G2' = merge commit M0 of the W4-01 fix-pack branch (development #2118 merged after T) (the last non-docs commit); AFS-W6-11 re-pin to M3: replay PASS (run `50301552995`) | `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` |
| Previous TEST_EXECUTION_SHA (AFS-W4-01-R1 first re-pin, historical) | inner commit T of the W4-01 fix-pack pull request; replay never dispatched (no result); superseded because development #2118 changed conftest.py, testing_support/pytest_environment_preflight.py and tests/unit/testing_support/test_pytest_environment_preflight.py after it (not a PASS of the new pin) | `43b0d6fc33bd03d184812b42705fbf35bba77f8f` |
| Previous TEST_EXECUTION_SHA (AFS-G2-01 re-pin, historical) | the replay was never dispatched (no result); superseded as current pin because the W4-01 fix pack changed scripts/governance/iiac_common.py and tests after it (not a PASS of the new pin) | `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3` |
| Previous TEST_EXECUTION_SHA (AFS-W3-22-P3 re-pin, historical) | the replay was never dispatched (no result); superseded as current pin because #2110 changed tests/unit/docs/test_known_red_classification.py and #2112 changed tests/unit/governance/test_merge_classifiers.py and tests/unit/governance/fixtures/known_red_open_row_replay.json after it (executable tree identity broke; not a PASS of the new pin) | `40188ce358ab47ae5ad7b3bef6589658824796d3` |
| Previous TEST_EXECUTION_SHA (AFS-W3-22-P3 re-pin, historical) | replay run `49549403947` PASS at `c8a23ad9e` (756 passed / 9 skipped / 0 failed); superseded as current pin because #2101 changed tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py after it (not a PASS of the new pin) | `c8a23ad9edbd186088d5b327c199b8bb560aec48` |
| Previous TEST_EXECUTION_SHA (AFS-W3-22-P3 re-pin, historical) | the replay run `49533191999` FAILED: failed at B5-F02 executable tree identity; pytest not executed; #2086 changed tests/unit/qualification/test_eder_p27_register_edits.py between S and the replay head (not a B6 PASS) | `6751dafefa564812cd8720680385490ee3d5c224` |
| Previous TEST_EXECUTION_SHA (AFS-W3-22-P3 re-pin, historical) | the replay run `49525869595` FAILED: 2 failed / 754 passed / 9 skipped; EBH7_MECHANISM_UNIQUE_COUNT 239 vs registry 240 in assert_ebh7_mechanism_registry_integrity, fixed by #2084 (6751dafef) (not a B6 PASS) | `2c8ca926322d26e90dcb1ee182f535d3bb7e800b` |
| Previous TEST_EXECUTION_SHA (P7 re-pin, historical) | the replay (run `43738431866`) 2 failed, 720 passed, 9 skipped in 149.26s (not a B6 PASS) | `d39a520dda965981a38f8e1a90ec5135ea5d508e` |
| EVIDENCE_PUBLICATION_SHA | Re-pin replay evidence pin; equals `TEST_EXECUTION_SHA` (the W1' merge commit cannot be pinned inside its own manifest; `evidence == test` is allowed by the integrity gate) | `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` |
| EBH7_B6_FINAL_GHA_REPLAY_HEAD_SHA | GHA L3 run `41238620036` checkout (634 tests: 625 passed / 9 skipped / 0 failed; F10 attestation PASS; skip disposition PASS; strict JUnit metadata PASS) | `73965c2eb3533dfb11ba5c57697316377f956bdd` |
| INDEPENDENT_ACCEPTANCE_BASELINE_SHA | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` (independently accepted tree = `EBH7_PREVIOUS_TEST_EXECUTION_SHA`; ancestor of the re-pinned TEST_EXECUTION_SHA; the re-pinned tree is not independently accepted) |
| B6_ACCEPTANCE_PUBLICATION_SHA | Commit publishing [`EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md`](EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md) — see roadmap §5 |
| FORMAL_CLOSURE_PUBLICATION_SHA | `df498b7a86197bd66fb4ef4758c05b59e34f538a` — OD-EBH7-08 @ [`EBH_7_OD_EBH7_08_CLOSURE_SIGNATURE_RECORD.md`](EBH_7_OD_EBH7_08_CLOSURE_SIGNATURE_RECORD.md) |

**Deprecated alias:** `CLOSURE_SHA` must not denote implementation while B6/OD-08 are OPEN.

**Re-pin (PDC-X P6):** `TEST_EXECUTION_SHA` moved from `dc18e36d9` to `146e7acf1` because the executable-tree identity gate rejects non-allowlisted paths changed after the pin (product fix PR #537 changed `intergrax/` and a non-allowlisted test helper). `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` stays at the accepted tree `dc18e36d9`, which is an ancestor of the new pin. Fresh replay result: pending.

**Final re-pin (PDC-X P7, T-IGX-041-J):** `TEST_EXECUTION_SHA` moved from `146e7acf1` to `d39a520dd`, the `development` tip taken after the last P7 repair merge, because the repairs changed paths outside the executable-identity allowlist. `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` stays at `dc18e36d9`; the re-pinned tree is not independently accepted. The replay, GitHub Actions run `43738431866`, failed (2 failed / 720 passed / 9 skipped; strict JUnit summary FAIL); the two failures are test defects fixed by T-IGX-041-Q (PR #593). No re-run and no new pin (Operator condition). Not a B6 PASS.

**Re-pin to `2c8ca9263` (AFS-W3-22-P3):** `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` moved from `d39a520dd` to `2c8ca926322d26e90dcb1ee182f535d3bb7e800b`, the `development` commit after the last product, test and classifier change. The replay is PENDING: it has not been dispatched and no result is claimed. `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` is unchanged. The replay of that pin later ran: run `49525869595` FAILED: 2 failed / 754 passed / 9 skipped; EBH7_MECHANISM_UNIQUE_COUNT 239 vs registry 240 in assert_ebh7_mechanism_registry_integrity, fixed by #2084 (6751dafef).

**Re-pin to `6751dafef` (AFS-W3-22-P3):** `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` moved from `2c8ca9263` to `6751dafefa564812cd8720680385490ee3d5c224`, the `development` commit after the last product, test and classifier change. The replay is PENDING: it has not been dispatched and no result is claimed. `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` is unchanged. The replay of that pin later ran: run `49533191999` FAILED: failed at B5-F02 executable tree identity; pytest not executed; #2086 changed tests/unit/qualification/test_eder_p27_register_edits.py between S and the replay head.

**Re-pin to `c8a23ad9e` (AFS-W3-22-P3):** `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` moved from `6751dafef` to `c8a23ad9edbd186088d5b327c199b8bb560aec48`, the `development` commit after the last product, test and classifier change. The replay is recorded: GHA run `49549403947` @ `540e7c50e5583e517553d113e751054807c972ce` PASS (756 passed / 9 skipped / 0 failed). `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` is unchanged.

**Re-pin to `40188ce35` (AFS-W3-22-P3):** `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` moved from `c8a23ad9e` to `40188ce358ab47ae5ad7b3bef6589658824796d3`, the `development` commit after the last product, test and classifier change (#2101 changed tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py after the previous pin). The replay is PENDING: it has not been dispatched and no result is claimed. `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` is unchanged.

**Re-pin to `35fbfa7ff` (AFS-G2-01):** `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` moved from `40188ce35` to `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3`, the G2 candidate S (`development` head after the last product, test and classifier change). #2110 changed tests/unit/docs/test_known_red_classification.py and #2112 changed tests/unit/governance/test_merge_classifiers.py and tests/unit/governance/fixtures/known_red_open_row_replay.json after it. The replay is PENDING: it has not been dispatched and no result is claimed. `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` is unchanged.

**Re-pin to `26e8fa20c` (AFS-W6-11, M3 candidate; product tree = G2 `bcb445293091656b47c22d6589b23398c0c23666`; previously `bcb445293` G2'', run `50294046843` PASS; the replay at the candidate, run `50299029977`, failed only B5-F01 because the MANIFEST still pinned G2''; replay PASS, run `50301552995`, 757 passed / 9 skipped / 0 failed). History - re-pin to `bcb445293` (AFS-W4-01-R3, G2'' = squash of #2123, parent `6379f3016`; previously `8736cf312` M0, a non-ancestor of development after #2119-#2121 were squash-merged) - history of the AFS-W4-01-R1 re-pin to `8736cf312`:** `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` moved from `35fbfa7ff` to `43b0d6fc33bd03d184812b42705fbf35bba77f8f` and then to `8736cf31228522f9a6579c5dcac0bbc7b2f659fa` (`8736cf312`, after development #2118 changed test infrastructure), the merge commit M0 of the W4-01 fix-pack branch (development #2118 merged after T) (G2', the last non-docs commit; every later commit of that pull request changes docs only). Historical note: the replay of this pin has since run (run `50301552995` PASS; see the replay records). `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` is unchanged.

**Protocol 03 rule (as certified at `dc18e36d9`):** `TEST_EXECUTION_SHA` equaled `EBH7_B6_FINAL_RECONCILIATION_IMPLEMENTATION_SHA`; `EBH7_B6_F10_TEST_EXECUTION_SHA` (`496016c0`), `EBH7_B6_CORRECTIVE_IMPLEMENTATION_SHA` (`8afff322`), the B5 test execution (`4eb7eb1a`) and `EBH7_CLOSURE_IMPLEMENTATION_SHA` (`d4937889`) are strict git ancestors, not the replayed tree. The new TEST tree differs from `496016c0` only by qualification tooling/tests (`scripts/qualification/ebh7_junit_evidence.py`, `tests/qualification/ebh_7/_ebh7_skip_disposition_register.py`, `test_ebh_7_b6_junit_skip_disposition_gates.py`, `_semantic_disposition_registry.py` skip-equivalent bindings), the allowlisted constants/B5 gate files and `.github/workflows/unit-tests.yml`; no production code (`intergrax/`, `agents/`, `applications/`) changed.

Integrity: `tests/qualification/ebh_7/_semantic_disposition_registry.py` pins `EBH7_SEMANTIC_DISPOSITION_SHA`; `tests/qualification/ebh_7/_ebh7_p03_evidence_integrity.py` pins SHA roles.
