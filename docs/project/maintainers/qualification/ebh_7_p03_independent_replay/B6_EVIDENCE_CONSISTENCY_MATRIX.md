# EBH-7 — B6 evidence consistency matrix (P03)

**Current pin (AFS-W6-11-P400):** `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `af686cd497310f2133eae49caac86428a2a77546` (FCS and M3 candidate, squash of #2389 on `development`, tree `ab4d80ba897605c28c0705997bbfeabf539a9310`; held paths equal G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; `MANIFEST.json`). Candidate moved (AFS-W6-11-P400): G2 is now `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` and the product tree at `277d417a70` is that of the earlier G2 `75879377930b`, so it cannot be M3 (I-3). The pin names a commit that exists before the pin is written; the commits after it that precede this re-pin change only files under `docs/project/maintainers/qualification/`. Replay at this pin: PASS, run 52577791260 (workflow_dispatch, ref `development`, replay head `5f0d22e11123658c1ed5bfa8634005c03097227d`; 769 tests: 760 passed, 9 skipped, 0 failed; artifact sha256 `94b3b4e17c92500f49e19a54039d69efd650d01cc0189cec81e19aed7f5c7835`; AFS-W6-11-P402). Independent B6 audit at this pin: PASS (AI auditor; [`EBH_7_B6_G9_VERDICT_RECORD.md`](../EBH_7_B6_G9_VERDICT_RECORD.md)). M3 is not pinned and not confirmed.

**Previous pin (AFS-W7-05-P302, history):** `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `277d417a70050850833c078bab1818be92d36145` (FCS and M3 candidate T4, tree `9bff9a20d0eee83dd0bb2e7c04e0962cb6eed93b`; held paths equal G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`; `MANIFEST.json`). Candidate moved (AFS-W7-05-P302): T4 is the squash of #2350 on `development` (test-pin, documentation and gate-record repairs; no held path). executable_identity_violations(ef79ae447d, 277d417a70) names paths outside the allowlist (documentation and test files changed by #2347, #2349, #2350 and #2351), so T4 and not T3 is the executable identity of this preparation. Run 51930252239 at the previous candidate ef79ae447d20f71099aea0a045c25c93f777cbe8 is history and is not evidence for this pin. Replay at this pin: PASS, run 51984358924 (workflow_dispatch, ref `afs-w7-t4-rebind`, replay head `2dc968f62ba2708636a8a9f410887c887e8ec07b`, 769 tests: 760 passed, 9 skipped, 0 failed; artifact sha256 `4ece02d3f0ab51ee5c8f166ea787b3e07cf644aed2c0eb93f3ad5580f8b9941e`). Independent B6 audit at this pin: PASS (AI auditor, independence OD-AF-80; [`EBH_7_B6_T4_VERDICT_RECORD.md`](../EBH_7_B6_T4_VERDICT_RECORD.md)). FCS and M3 are pinned at T4 by the delegates under OD-AF-51 (records [`AFS_W4_04_FCS_T4_RECORD.md`](../arch_freeze_program/AFS_W4_04_FCS_T4_RECORD.md) and [`AFS_W6_11_M3_PIN_T4_RECORD.md`](../arch_freeze_program/AFS_W6_11_M3_PIN_T4_RECORD.md)), not ratified by the Operator. Every statement below that names another pin as current is history. Replay dispatch: `gh workflow run unit-tests.yml --ref afs-w7-t4-rebind -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=277d417a70050850833c078bab1818be92d36145 -f ebh7_evidence_publication_sha=277d417a70050850833c078bab1818be92d36145`. The dispatch is valid only while the replay head differs from the candidate in allowlisted paths only.

**Previous pin (AFS-W7-05-P271, history):** `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `ef79ae447d20f71099aea0a045c25c93f777cbe8` (FCS and M3 candidate, squash of #2341 on `development`, tree `ef370af6264c060ca44ace55221360f3df0a9ad0`; product tree = G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`; `MANIFEST.json`). Candidate moved (AFS-W7-05-P271): executable_identity_violations(5af5b4af1c, ef79ae447d) names four paths outside the allowlist, changed by #2338, #2339 and #2340 (three delivery specifications and plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md), so the previous candidate cannot be M3 (I-2). Runs at the previous candidate 5af5b4af1cf95c8335df18f952e6a156acffef17 are history and are not evidence for this pin: 51918338700 FAILED, 51923456946 PASSED (760 passed, 9 skipped, 0 failed, replay head c23e37e865). Replay at this pin: PASS, run 51930252239 (workflow_dispatch, ref `development`, replay head `cdadac49d8fe0e65351d2b0b55370f6900c45a3c`; 769 tests: 760 passed, 9 skipped, 0 failed; artifact sha256 `d4a4d2947be9ea8c8e67e7b8aeff66638e969004e127b36505e6964854237b68`; AFS-W7-05-P275). Independent B6 audit at this pin (AFS-W7-05-P272): PASS, given by an AI auditor; the Operator recognized the auditor's independence for this candidate (OD-AF-77); the audit itself is not an M3 pin (M3 is pinned separately by the delegate, AFS-W7-05-P281) and no other B6 acceptance is declared ([`EBH_7_B6_T3_VERDICT_RECORD.md`](../EBH_7_B6_T3_VERDICT_RECORD.md)). Every statement below that names another pin as current is history. Replay dispatch used: `gh workflow run unit-tests.yml --ref development -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=ef79ae447d20f71099aea0a045c25c93f777cbe8 -f ebh7_evidence_publication_sha=ef79ae447d20f71099aea0a045c25c93f777cbe8`. The verdict and the run hold only while development differs from the candidate in allowlisted paths only.

**Independent B6 row at T3**, verbatim as signed by the independent auditor (AI auditor; transcribed by the orchestrator; full text [`EBH_7_B6_T3_VERDICT_RECORD.md`](../EBH_7_B6_T3_VERDICT_RECORD.md)):

| Item | Candidate | Result | Evidence and limits |
| --- | --- | --- | --- |
| AFS-W6-11 independent B6 audit (AFS-W7-05-P272) | `ef79ae447d20f71099aea0a045c25c93f777cbe8`, judged at `cdadac49d8fe0e65351d2b0b55370f6900c45a3c` | PASS | Replay run 51930252239: 769 tests, 760 passed, 9 skipped (all registered, evidence nodes passed), 0 failed; F10 attestation PASS (71 nodes); artifact sha256 `d4a4d2947be9ea8c8e67e7b8aeff66638e969004e127b36505e6964854237b68`. Identity violations T3 to head: 0. Held paths equal G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`. Digests 14/14. C4 rules 15/15 exact-path and legitimate; mechanism count 241 faithful. Open FIX rows: 0; EXPECTED-RED-UNTIL rows: 0. Not an M3 pin, not a B6 acceptance, no global FRZ PASS. AI auditor; independence ruling for this candidate pending. |

**Update 2026-12-26** (AFS-W7-05-P281): the row above is the auditor's signed text and is not edited. The independence it records as pending is recognized by the Operator for this candidate (OD-AF-77); M3 is pinned by the delegate ([`AFS_W6_11_M3_PIN_T3_RECORD.md`](../arch_freeze_program/AFS_W6_11_M3_PIN_T3_RECORD.md)).

**Previous pin (AFS-W7-05-P267, history):** `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `5af5b4af1cf95c8335df18f952e6a156acffef17` (FCS and M3 candidate, squash of #2336 on `development`, tree `e8b17fb7b4a2f3fefb46851d0000827ec568e3f7`; product tree = G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`; `MANIFEST.json`). Candidate replaced (AFS-W7-05-P267): the AFS-W7-05-P265 candidate `6e05259d68` was on the branch of #2336, which was integrated as a squash, so it is not an ancestor of `development`; no replay and no audit ran at it. Replay at this pin: run 51918338700 FAILED at replay head b7606d2721 (4 failed / 756 passed / 9 skipped: two closure evidence audit nodes (the generated matrix still named TEST_EXECUTION_SHA 9d91c8120c) and two mechanism registry nodes (EBH7_MECHANISM_UNIQUE_COUNT 240, registry 241: the composition roots document_parser_settings_resolution, media_resolution and web_search_resolution were added to intergrax/integrations/registry/ and catalog_manifests and runtime_binding were removed, all inside G2)). Repaired in AFS-W7-05-P269 inside the executable-identity allowlist; The repeat run 51923456946 PASSED (769 tests: 760 passed, 9 skipped, 0 failed) at replay head c23e37e86567691e419a18b8d3b4aa5a37af03a4; that is the head of the fix branch afs-phase-c-replay-fix, not a development tip: development after #2340 differs from the candidate outside the allowlist and the workflow declares no replay-head input. It is evidence awaiting the independent B6 audit, not a B6 verdict. Every statement below that names another pin as current is history. Replay dispatch used at that pin: `gh workflow run unit-tests.yml --ref afs-phase-c-replay-fix -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=5af5b4af1cf95c8335df18f952e6a156acffef17 -f ebh7_evidence_publication_sha=5af5b4af1cf95c8335df18f952e6a156acffef17`.

**Generated for independent reconciliation @ HEAD ancestry of TEST_EXECUTION_SHA.**  
**Authority:** executable gates cited below; this table is checked by `_ebh7_p03_evidence_integrity.py`.

## SHA roles (Protocol 03)

| Role | SHA |
| --- | --- |
| EBH7_CLOSURE_IMPLEMENTATION_SHA (pre-B6 terminal closure) | `d4937889fc0b07515649dbdddf602df2a4415489` |
| EBH7_B6_CORRECTIVE_IMPLEMENTATION_SHA | `8afff322cb2525f0106c2bbccf2d44f682d3e0df` |
| TEST_EXECUTION_SHA (= replay tree; AFS-W6-11-P400; replay PASS run `52577791260`, 760 passed, 9 skipped, 0 failed; B6 audit PASS, AFS-W6-11-P402; M3 not pinned) | `af686cd497310f2133eae49caac86428a2a77546` |
| Previous TEST_EXECUTION_SHA (historical; AFS-W6-11-P64 re-pin to the M3 candidate 9d91c8120c (merge of #2306; M3 pin pending under OD-AF-51, section 1.8a rule 3); product tree = G2 `ac333eac83a4`; replay at this pin PASS (run `51553970662`, 757 passed, 9 skipped, 0 failed); independent B6 audit verdict PASS (AI auditor; independence ruled by the Operator for this candidate on 2026-12-24, quoted in 'arch_freeze_program/w6_audits/AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md'; formal decision file pending); M3 pin pending under OD-AF-51; B6 acceptance OPEN) | `9d91c8120c83b6de36e1d7f164f78e351ee97002` |
| Previous TEST_EXECUTION_SHA (AFS-W7-02 re-pin to the ratified M3, historical, run `50872814980` PASS; independent B6 audit verdict PASS at that pin only; B6 acceptance not declared) | `026479a835588a281517cf302e390e6770b725bc` |
| Previous TEST_EXECUTION_SHA (AFS-W6-11 re-pin to M3' after AFS-W7-02 correction #2198, historical, run `50340215596` PASS) | `4ca3faaa6c935424ecfb4ac027ae6222317cb412` |
| Previous TEST_EXECUTION_SHA (AFS-W3-22-P3 re-pin, historical, run `49549403947` PASS) | `c8a23ad9edbd186088d5b327c199b8bb560aec48` |
| Previous TEST_EXECUTION_SHA (AFS-W3-22-P3 re-pin, historical, run `49533191999`) | `6751dafefa564812cd8720680385490ee3d5c224` |
| Previous TEST_EXECUTION_SHA (AFS-W3-22-P3 re-pin, historical, run `49525869595`) | `2c8ca926322d26e90dcb1ee182f535d3bb7e800b` |
| Previous TEST_EXECUTION_SHA (P7 re-pin, historical, run `43738431866`) | `d39a520dda965981a38f8e1a90ec5135ea5d508e` |
| Previous TEST_EXECUTION_SHA (historical, run `41238620036`) | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` |
| EBH7_B6_F10_TEST_EXECUTION_SHA (historical, run `41231430749`) | `496016c0cf6cc5cf1f9a29d885677605dd0415d3` |
| EBH7_B5_TEST_EXECUTION_SHA (historical) | `4eb7eb1a89f82215d5356aa7d000198e432777b0` |
| EVIDENCE_PUBLICATION_SHA | see `MANIFEST.json` |
| INDEPENDENT_ACCEPTANCE_BASELINE_SHA (independently accepted tree; not re-accepted at the re-pinned TEST) | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` |
| B6 acceptance publication | see pass record + `MANIFEST.json` → `B6_ACCEPTANCE_PUBLICATION_SHA` |

## Normative outcomes (effective)

| Domain | Count | Gate / SSOT |
| --- | --- | --- |
| RPL-H QUALIFIED | **56 / 56**; B6-open **0** | `_rpl_h_normative_evidence.py`, `test_ebh7_batch_c_rpl_semantic_verdict_counts_recorded` |
| TEN-E2E EXACT / OPEN | **26 EXACT / 0 OPEN** | `_semantic_disposition_registry.py`, `semantic_exact_counts()` |
| XDM EXACT / OPEN | **34 EXACT / 0 OPEN** | `_semantic_proof_binding_audit.py`, `test_ebh7_semantic_exact_blocker_counts_registered` |
| XDM COMPOSED_PROXY | **0** | `assert_ebh7_ten_xdm_evidence_ssot` |
| PROHIBITED unresolved | **0** | `test_ebh6_prohibited_unresolved_zero` (L3 profile) |

## L3 replay (MANIFEST `pytest_profile.last_replay`)

**Re-pin replay at `9d91c8120c` (AFS-W6-11-P64, the M3 candidate 9d91c8120c (merge of #2306; M3 pin pending under OD-AF-51, section 1.8a rule 3); product tree = G2 `ac333eac83a428f0db1f986fe63234cfb826320f`): replay PASS. The independent B6 audit verdict PASS (AI auditor; independence ruled by the Operator for this candidate on 2026-12-24, quoted in 'arch_freeze_program/w6_audits/AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md'; formal decision file pending); M3 pin pending under OD-AF-51. B6 acceptance is OPEN.** GHA run `51553970662` (workflow_dispatch profile `ebh7_p3_l3`, ref development, job `ebh7-p03-l3-qualification`, replay head `280bb9eb19af1df634258d7ad1ae82231a984025`, AFS-W6-11-P64 re-pin #2307; TEST = EVIDENCE `9d91c8120c83b6de36e1d7f164f78e351ee97002`; conclusion success; artifact `ebh7-p03-l3-9d91c8120c83b6de36e1d7f164f78e351ee97002` digest `sha256:22afb7b62a784627ea5b4b51e85f4f70ed9c6f651b52b19cc85d21b7e28e0dfc`): `meta.txt` qualification_status=COMPLETED_PASS, pytest_exit_code=0, all four `*.exit` files 0 (pytest, junit-summary, f10-attestation, skip-disposition); manifest_pins, immutable_git_objects, immutable_working_tree, executable_tree_identity, git_status_clean PASS; f10_attestation PASS nodes=71 problems=0 (5 verdicts, 0 failed obligations); `junit_summary=PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`; skip_disposition PASS skipped=9 registered=9 problems=0 (nine ACCEPTED_NA dispositions, listed in the replay record). The independent B6 audit verdict PASS (AI auditor; independence ruled by the Operator for this candidate on 2026-12-24, quoted in 'arch_freeze_program/w6_audits/AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md'; formal decision file pending); M3 pin pending under OD-AF-51. B6 acceptance is OPEN.

**Previous pin (historical, superseded as current), re-pin replay at `026479a835` (AFS-W7-02, ratified M3, product tree = G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`): replay PASS. The independent B6 audit verdict at this pin is PASS (`../arch_freeze_program/w7_records/AFS_W7_02_B6_M3_VERDICT_RECORD.md`); the auditor's independence at this M3 is ruled by OD-AF-47 ruling 5; B6 acceptance is not declared. The replay and the audit verdict at this pin are observed at 026479a8, to be repeated at the new M3 (OD-AF-48).** GHA run `50872814980` (workflow_dispatch profile `ebh7_p3_l3`, ref development, job `ebh7-p03-l3-qualification`, replay head `4b1d8d912ffdc69bf80f1b7966f51dd38ced9d3b`, AFS-W7-02 re-pin #2276; TEST = EVIDENCE `026479a835588a281517cf302e390e6770b725bc`; conclusion success; artifact `ebh7-p03-l3-026479a835588a281517cf302e390e6770b725bc` digest `sha256:4db7c408464169bfdb71120a61383c3e6b2e57876368dec3eb1b9f686b617715`): `meta.txt` qualification_status=COMPLETED_PASS, pytest_exit_code=0, all four `*.exit` files 0 (pytest, junit-summary, f10-attestation, skip-disposition); manifest_pins, immutable_git_objects, immutable_working_tree, executable_tree_identity, git_status_clean PASS; f10_attestation PASS nodes=71 problems=0 (5 verdicts, 0 failed obligations); `junit_summary=PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`; skip_disposition PASS skipped=9 registered=9 problems=0 (nine ACCEPTED_NA dispositions, listed in the replay record). The independent B6 audit verdict at this pin is PASS (AFS-W7-02, `../arch_freeze_program/w7_records/AFS_W7_02_B6_M3_VERDICT_RECORD.md`); the auditor's independence at this M3 is ruled by OD-AF-47 ruling 5; B6 acceptance is not declared here. The replay and the audit verdict at this pin are observed at 026479a8, to be repeated at the new M3 (OD-AF-48).

**Previous pin (historical, superseded as current), re-pin replay at `4ca3faaa6` (AFS-W6-11 after AFS-W7-02 correction #2198; M3', product tree = G2 `bcb445293091656b47c22d6589b23398c0c23666`): PASS (replay). Independent B6 verdict at M3': PASS WITH CONDITIONS (`../arch_freeze_program/w6_audits/AFS_W6_11_B6_AUDIT_VERDICT_M3PRIME.md`); conditions (a) and (c) met, (b') met by this record, (d) is the Operator decision for AFS-W6-12.** GHA run `50340215596` (workflow_dispatch profile `ebh7_p3_l3`, ref development, replay head `151951fdf63656ed4284ad35933b50484560b327`, AFS-W6-11 MANIFEST re-pin #2199; TEST = EVIDENCE `4ca3faaa6c935424ecfb4ac027ae6222317cb412`; conclusion success): `RESULT=PASS (B5-F01)`; manifest_pins, immutable_git_objects, immutable_working_tree, executable_tree_identity, git_status_clean PASS; f10_attestation PASS nodes=71 problems=0; `junit_summary=PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`; skip_disposition PASS skipped=9 registered=9 problems=0. The older counts below belong to previous pins.

**Previous pin, re-pin replay at `26e8fa20c` (AFS-W6-11, M3 candidate; historical; product tree = G2 `bcb445293091656b47c22d6589b23398c0c23666`): PASS (replay). Independent B6 verdict: PASS WITH CONDITIONS (`../arch_freeze_program/w6_audits/AFS_W6_11_B6_INDEPENDENT_AUDIT.md`); conditions (a) and (b) are met, (c) is open for AFS-W6-12.** GHA run `50301552995` (replay head `e3d934be70669dfabcdd59e0f67120f329d92a98`, AFS-W6-11 MANIFEST re-pin #2191; TEST = EVIDENCE `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0`): `RESULT=PASS (B5-F01)`; manifest_pins, immutable_git_objects, immutable_working_tree, executable_tree_identity, git_status_clean PASS; f10_attestation PASS nodes=71 problems=0; `junit_summary=PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`; skip_disposition PASS skipped=9 registered=9 problems=0. The older counts below belong to previous pins.

**Re-pin replay at `c8a23ad9e` (historical): PASS.** GitHub Actions run `49549403947` @ `540e7c50e5583e517553d113e751054807c972ce` ended `756 passed / 9 skipped / 0 failed` (JUnit 765 tests, F10 attestation 71 nodes, skip disposition 9/9); it belongs to the previous pin, not to the current one.

**Re-pin replay at `6751dafef` (historical): FAILED.** run `49533191999` FAILED: failed at B5-F02 executable tree identity; pytest not executed; #2086 changed tests/unit/qualification/test_eder_p27_register_edits.py between S and the replay head. Not a B6 PASS.

**Re-pin replay at `2c8ca9263` (historical): FAILED.** run `49525869595` FAILED: 2 failed / 754 passed / 9 skipped; EBH7_MECHANISM_UNIQUE_COUNT 239 vs registry 240 in assert_ebh7_mechanism_registry_integrity, fixed by #2084 (6751dafef). Not a B6 PASS.

**P7 re-pin replay at `d39a520dd` (historical): FAILED.** TEST_EXECUTION_SHA was re-pinned to `d39a520dda965981a38f8e1a90ec5135ea5d508e` (PDC-X P7, T-IGX-041-J). The one L3 replay at this pin, GitHub Actions run `43738431866`, ended `2 failed / 720 passed / 9 skipped`, with the strict JUnit summary FAIL (duplicate testcase). It is not a B6 PASS and not evidence of a green L3; the two failures are test defects fixed by T-IGX-041-Q (PR #593) and there is no re-run and no new pin (Operator condition). The independent acceptance (scoped) stays bound to `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` `dc18e36d9…`; the re-pinned tree is not independently accepted.

Previous authoritative replay (historical, kept in `MANIFEST.json` → `pytest_profile.historical_replays`): final reconciliation GitHub Actions run `41238620036` @ `73965c2ea…` (TEST `dc18e36d9…`; JUnit 634 tests; recorded in `EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md`). Older historical (superseded): B6-F10 run `41231430749` @ `e6ff57b13…` (TEST `496016c0c…`, JUnit 590 tests: 581 passed / 9 skipped). Skipped tests: nine individual dispositions in [`EBH_7_SKIP_DISPOSITION_REGISTER.md`](EBH_7_SKIP_DISPOSITION_REGISTER.md). The historical B5 run (`4eb7eb1a…`, 195 passed) shadowed the `ebh_7` directory (F10-P03-PROFILE-SHADOW).

| Field | Previous replay `41238620036` (historical, TEST `dc18e36d9`) | Final re-pin replay (TEST `d39a520dda965981a38f8e1a90ec5135ea5d508e`) |
| --- | --- | --- |
| JUnit tests | **634** | unknown (strict JUnit summary FAIL: duplicate testcase) |
| Passed | **625** | **720** (pytest summary) |
| Skipped | **9** (nine individual `ACCEPTED_NA` dispositions; 0 unregistered / 0 stale) | **9** (pytest summary; skip disposition FAIL, not produced) |
| Failed / errors | **0 / 0** | **2** / unknown (two test defects, see the GitHub Actions replay record) |
| Xfailed | **0** | unknown |
| Profile | `MANIFEST.json` → `pytest_profile.command` | same profile |
| Log | GHA run `41238620036` artifact `ebh7-p03-l3-dc18e36d971c93c8f631fbc86f73149d1b81b4d7` (pytest.log, junit.xml, meta.txt, junit-summary.json, skip-disposition.json, f10-attestation.json) | GHA run `43738431866` artifact `ebh7-p03-l3-d39a520dda965981a38f8e1a90ec5135ea5d508e` (pytest.log, junit.xml, meta.txt, junit-summary.json, f10-attestation.json; no skip-disposition.json) |

## INT2E / ECAP

| Scope | Status |
| --- | --- |
| INT2E bundle regression | In L3 profile (`test_ebh_7_int2e_bundle_regression.py`) |
| ECAP C1–C5 + mutation | `test_b6_f10_normative_certification_computed` (computed), `test_ebh_7_b6_f10_certification_adversarial.py`, `test_ebh_7_certification_ssot_gates.py`, `test_ebh_7_certification_mutation_fail_closed.py` |

## G01–G09 closure audit

| Item | Status |
| --- | --- |
| Closure evidence matrix | [`EBH_7_CLOSURE_EVIDENCE_AUDIT_MATRIX.md`](EBH_7_CLOSURE_EVIDENCE_AUDIT_MATRIX.md) — **0 OPEN_FINDING** @ SSOT |
| Gate | `test_ebh_7_closure_evidence_audit_gates.py` |

## B6 readiness

| Claim | Status |
| --- | --- |
| Independent B6 PASS | **ISSUED — PASS (SCOPED)** @ [`EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md`](../EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md) (auditor **ChatGPT**, 2026-11-01) |
| OD-EBH7-08 | **APPROVED** (2026-11-01) |
| Parent EBH-7 | **CLOSED — INDEPENDENTLY ACCEPTED (SCOPED)** |
| Banner | `MANIFEST.json` → `certification_banner` |

## Historical superseded (provenance only)

| Item | Superseded state | Effective state |
| --- | --- | --- |
| TEN semantic | 14 EXACT / 12 OPEN @ W1W2 recon | 26 EXACT / 0 OPEN |
| XDM semantic | 16 EXACT / 18 OPEN @ correction wave | 34 EXACT / 0 OPEN |
| RPL Package C review | 51× PARTIAL agent inventory | 56× QUALIFIED normative |

See [`EBH_7_INDEPENDENT_AUDIT_CORRECTIVE_FINDINGS.md`](../EBH_7_INDEPENDENT_AUDIT_CORRECTIVE_FINDINGS.md) § B6-F03 / F04.
