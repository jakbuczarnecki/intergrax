# EBH-7 — Protocol 03 L3 GitHub Actions replay record

**Current pin (AFS-W6-11-P400):** `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `af686cd497310f2133eae49caac86428a2a77546` (FCS and M3 candidate, squash of #2389 on `development`, tree `ab4d80ba897605c28c0705997bbfeabf539a9310`; held paths equal G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; `MANIFEST.json`). Candidate moved (AFS-W6-11-P400): G2 is now `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` and the product tree at `277d417a70` is that of the earlier G2 `75879377930b`, so it cannot be M3 (I-3). The pin names a commit that exists before the pin is written; the commits after it that precede this re-pin change only files under `docs/project/maintainers/qualification/`. Replay at this pin: PASS, run 52577791260 (workflow_dispatch, ref `development`, replay head `5f0d22e11123658c1ed5bfa8634005c03097227d`; 769 tests: 760 passed, 9 skipped, 0 failed; artifact sha256 `94b3b4e17c92500f49e19a54039d69efd650d01cc0189cec81e19aed7f5c7835`; AFS-W6-11-P402). Independent B6 audit at this pin: PASS (AI auditor; [`EBH_7_B6_G9_VERDICT_RECORD.md`](../EBH_7_B6_G9_VERDICT_RECORD.md)). M3 is not pinned and not confirmed.

**Previous pin (AFS-W7-05-P302, history):** `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `277d417a70050850833c078bab1818be92d36145` (FCS and M3 candidate T4, tree `9bff9a20d0eee83dd0bb2e7c04e0962cb6eed93b`; held paths equal G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`; `MANIFEST.json`). Candidate moved (AFS-W7-05-P302): T4 is the squash of #2350 on `development` (test-pin, documentation and gate-record repairs; no held path). executable_identity_violations(ef79ae447d, 277d417a70) names paths outside the allowlist (documentation and test files changed by #2347, #2349, #2350 and #2351), so T4 and not T3 is the executable identity of this preparation. Run 51930252239 at the previous candidate ef79ae447d20f71099aea0a045c25c93f777cbe8 is history and is not evidence for this pin. Replay at this pin: PASS, run 51984358924 (workflow_dispatch, ref `afs-w7-t4-rebind`, replay head `2dc968f62ba2708636a8a9f410887c887e8ec07b`, 769 tests: 760 passed, 9 skipped, 0 failed; artifact sha256 `4ece02d3f0ab51ee5c8f166ea787b3e07cf644aed2c0eb93f3ad5580f8b9941e`). Independent B6 audit at this pin: PASS (AI auditor, independence OD-AF-80; [`EBH_7_B6_T4_VERDICT_RECORD.md`](../EBH_7_B6_T4_VERDICT_RECORD.md)). FCS and M3 are pinned at T4 by the delegates under OD-AF-51 (records [`AFS_W4_04_FCS_T4_RECORD.md`](../arch_freeze_program/AFS_W4_04_FCS_T4_RECORD.md) and [`AFS_W6_11_M3_PIN_T4_RECORD.md`](../arch_freeze_program/AFS_W6_11_M3_PIN_T4_RECORD.md)), not ratified by the Operator. Every statement below that names another pin as current is history. Replay dispatch: `gh workflow run unit-tests.yml --ref afs-w7-t4-rebind -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=277d417a70050850833c078bab1818be92d36145 -f ebh7_evidence_publication_sha=277d417a70050850833c078bab1818be92d36145`. The dispatch is valid only while the replay head differs from the candidate in allowlisted paths only.

**Previous pin (AFS-W7-05-P271, history):** `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `ef79ae447d20f71099aea0a045c25c93f777cbe8` (FCS and M3 candidate, squash of #2341 on `development`, tree `ef370af6264c060ca44ace55221360f3df0a9ad0`; product tree = G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`; `MANIFEST.json`). Candidate moved (AFS-W7-05-P271): executable_identity_violations(5af5b4af1c, ef79ae447d) names four paths outside the allowlist, changed by #2338, #2339 and #2340 (three delivery specifications and plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md), so the previous candidate cannot be M3 (I-2). Runs at the previous candidate 5af5b4af1cf95c8335df18f952e6a156acffef17 are history and are not evidence for this pin: 51918338700 FAILED, 51923456946 PASSED (760 passed, 9 skipped, 0 failed, replay head c23e37e865). Replay at this pin: PASS, run 51930252239 (workflow_dispatch, ref `development`, replay head `cdadac49d8fe0e65351d2b0b55370f6900c45a3c`; 769 tests: 760 passed, 9 skipped, 0 failed; artifact sha256 `d4a4d2947be9ea8c8e67e7b8aeff66638e969004e127b36505e6964854237b68`; AFS-W7-05-P275). Independent B6 audit at this pin (AFS-W7-05-P272): PASS, given by an AI auditor; the Operator recognized the auditor's independence for this candidate (OD-AF-77); the audit itself is not an M3 pin (M3 is pinned separately by the delegate, AFS-W7-05-P281) and no other B6 acceptance is declared ([`EBH_7_B6_T3_VERDICT_RECORD.md`](../EBH_7_B6_T3_VERDICT_RECORD.md)). Every statement below that names another pin as current is history. Replay dispatch used: `gh workflow run unit-tests.yml --ref development -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=ef79ae447d20f71099aea0a045c25c93f777cbe8 -f ebh7_evidence_publication_sha=ef79ae447d20f71099aea0a045c25c93f777cbe8`. The verdict and the run hold only while development differs from the candidate in allowlisted paths only.

**Previous pin (AFS-W7-05-P267, history):** `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `5af5b4af1cf95c8335df18f952e6a156acffef17` (FCS and M3 candidate, squash of #2336 on `development`, tree `e8b17fb7b4a2f3fefb46851d0000827ec568e3f7`; product tree = G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`; `MANIFEST.json`). Candidate replaced (AFS-W7-05-P267): the AFS-W7-05-P265 candidate `6e05259d68` was on the branch of #2336, which was integrated as a squash, so it is not an ancestor of `development`; no replay and no audit ran at it. Replay at this pin: run 51918338700 FAILED at replay head b7606d2721 (4 failed / 756 passed / 9 skipped: two closure evidence audit nodes (the generated matrix still named TEST_EXECUTION_SHA 9d91c8120c) and two mechanism registry nodes (EBH7_MECHANISM_UNIQUE_COUNT 240, registry 241: the composition roots document_parser_settings_resolution, media_resolution and web_search_resolution were added to intergrax/integrations/registry/ and catalog_manifests and runtime_binding were removed, all inside G2)). Repaired in AFS-W7-05-P269 inside the executable-identity allowlist; The repeat run 51923456946 PASSED (769 tests: 760 passed, 9 skipped, 0 failed) at replay head c23e37e86567691e419a18b8d3b4aa5a37af03a4; that is the head of the fix branch afs-phase-c-replay-fix, not a development tip: development after #2340 differs from the candidate outside the allowlist and the workflow declares no replay-head input. It is evidence awaiting the independent B6 audit, not a B6 verdict. Every statement below that names another pin as current is history. Replay dispatch used at that pin: `gh workflow run unit-tests.yml --ref afs-phase-c-replay-fix -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=5af5b4af1cf95c8335df18f952e6a156acffef17 -f ebh7_evidence_publication_sha=5af5b4af1cf95c8335df18f952e6a156acffef17`.

**Status:** AFS-W6-11-P402 at the current pin: replay PASS, run `52577791260`; independent B6 audit PASS; M3 not pinned. The earlier status below is history: AFS-W6-11-P400 re-pin to the FCS and M3 candidate af686cd497 (held paths equal G2 `4d605cc0ce7e`); replay PENDING (not dispatched); independent B6 audit PENDING; M3 not pinned; previous pin `277d417a70`. The earlier status below is history: AFS-W7-05-P302 re-pin to the FCS and M3 candidate 277d417a70 (held paths equal G2 `75879377930b`; FCS and M3 pinned by the delegates; replay PASS, run `51984358924` (replay head `2dc968f62b`, 760 passed, 9 skipped, 0 failed); independent B6 audit PASS (AI auditor, independence OD-AF-80); previous pin `ef79ae447d`). The earlier status below is history: AFS-W7-05-P271 re-pin to the FCS and M3 candidate ef79ae447d (squash of #2341 on `development`; product tree = G2 `75879377930b`; FCS and M3 pinned by the delegate; replay PASS, run `51930252239`; B6 audit PASS (AI auditor, independence recognized by OD-AF-77); previous pin `5af5b4af1c`). The earlier status below is history: AFS-W7-05-P267 re-pin to the FCS and M3 candidate 5af5b4af1c (squash of #2336 on `development`; product tree = G2 `75879377930b`; pins pending the delegate; replay PASS, run `51923456946`; independent B6 PENDING; previous pin `9d91c8120c`). Replays at `5af5b4af1cf95c8335df18f952e6a156acffef17`: run `51918338700` FAILED, run `51923456946` PASS (replay head `c23e37e86567691e419a18b8d3b4aa5a37af03a4`, the fix branch head). The earlier status below is history: AFS-W6-11-P64 re-pin to the M3 candidate 9d91c8120c (merge of #2306; M3 pin pending under OD-AF-51, section 1.8a rule 3), `9d91c8120c83b6de36e1d7f164f78e351ee97002` (tree `b1a2f70551ae470cf2bfe45be1bf1acf88d32832`; product tree = G2 `ac333eac83a428f0db1f986fe63234cfb826320f`): replay PASS (run `51553970662`, 757 passed, 9 skipped, 0 failed); independent B6 audit verdict PASS (AI auditor; independence ruled by the Operator for this candidate on 2026-12-24, quoted in 'arch_freeze_program/w6_audits/AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md'; formal decision file pending); M3 pin pending under OD-AF-51; B6 acceptance OPEN. Previous re-pin, AFS-W7-02 to the Operator-ratified M3 `026479a835588a281517cf302e390e6770b725bc` (merge of #2274, tree `a3487483837c9bbbac4b5aabcacaf42b5dbca9ac`, ratified 2026-12-21T18:07:33Z; product tree = G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`): replay PASS (run `50872814980`, 757 passed, 9 skipped, 0 failed; independent B6 audit verdict PASS; independence ruled by OD-AF-47 ruling 5; B6 acceptance not declared; observed at 026479a8, to be repeated at the new M3). Previous re-pin `4ca3faaa6` (M3'): run `50340215596` PASS (757 passed, 9 skipped, 0 failed). Previous re-pin `26e8fa20c` (M3 candidate): run `50301552995` PASS (757 passed, 9 skipped, 0 failed). Previous re-pin `bcb445293` (AFS-W4-01-R3, G2''): run `50294046843` PASS (757 passed, 9 skipped, 0 failed). Previous re-pin `8736cf312` (AFS-W4-01-R1, M0; replay never dispatched, no result; superseded because M0 is not an ancestor of development after #2119-#2121 were squash-merged and has no development push run). Previous re-pin `43b0d6fc3` (first AFS-W4-01-R1 pin T `43b0d6fc33bd03d184812b42705fbf35bba77f8f`; replay never dispatched, no result; superseded by development #2118). Previous re-pin `35fbfa7ff` (AFS-G2-01): replay never dispatched, no result (superseded by the W4-01 fix pack). Previous re-pin `40188ce35`: replay never dispatched, no result (superseded: #2110 changed tests/unit/docs/test_known_red_classification.py and #2112 changed tests/unit/governance/test_merge_classifiers.py and tests/unit/governance/fixtures/known_red_open_row_replay.json after it). Re-pin before it, `c8a23ad9e`: run `49549403947` PASS (756 passed / 9 skipped / 0 failed; see *Re-pin replay at `c8a23ad9e`*, historical). Previous re-pin `6751dafef`: run `49533191999` FAILED: failed at B5-F02 executable tree identity; pytest not executed; #2086 changed tests/unit/qualification/test_eder_p27_register_edits.py between S and the replay head. Previous re-pin `2c8ca9263`: run `49525869595` FAILED: 2 failed / 754 passed / 9 skipped; EBH7_MECHANISM_UNIQUE_COUNT 239 vs registry 240 in assert_ebh7_mechanism_registry_integrity, fixed by #2084 (6751dafef). Earlier status: PDC-X P7 final re-pin (T-IGX-041-J) — `TEST_EXECUTION_SHA` re-pinned to `d39a520dda965981a38f8e1a90ec5135ea5d508e`; the one L3 replay at this pin (run `43738431866`) **FAILED** (see *Re-pin replay*). Run `41238620036` (TEST `dc18e36d9`) is the previous final reconciliation replay and is historical. Not a B6 PASS.

## Current roles

| Role | SHA |
| --- | --- |
| TEST_EXECUTION_SHA (qualification code) | `af686cd497310f2133eae49caac86428a2a77546` (AFS-W6-11-P400; FCS and M3 candidate; run `52577791260` PASS) |
| Previous TEST_EXECUTION_SHA, AFS-W6-11-P64 re-pin (historical) | `9d91c8120c83b6de36e1d7f164f78e351ee97002` (AFS-W6-11-P64 re-pin to the M3 candidate 9d91c8120c (merge of #2306; M3 pin pending under OD-AF-51, section 1.8a rule 3); product tree = G2 `ac333eac83a4`) |
| Previous TEST_EXECUTION_SHA, AFS-W7-02 re-pin to the ratified M3 (historical) | `026479a835588a281517cf302e390e6770b725bc`; run `50872814980` PASS |
| Previous TEST_EXECUTION_SHA, AFS-W6-11 re-pin to M3' (historical) | `4ca3faaa6c935424ecfb4ac027ae6222317cb412`; run `50340215596` PASS |
| Previous TEST_EXECUTION_SHA, AFS-W6-11 re-pin to the M3 candidate (historical) | `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0`; run `50301552995` PASS |
| Previous TEST_EXECUTION_SHA, AFS-W4-01-R3 re-pin (historical) | `bcb445293091656b47c22d6589b23398c0c23666` |
| Previous TEST_EXECUTION_SHA, AFS-W3-22-P3 re-pin (historical) | `c8a23ad9edbd186088d5b327c199b8bb560aec48` |
| Previous TEST_EXECUTION_SHA, AFS-W3-22-P3 re-pin (historical) | `6751dafefa564812cd8720680385490ee3d5c224` |
| Previous TEST_EXECUTION_SHA, AFS-W3-22-P3 re-pin (historical) | `2c8ca926322d26e90dcb1ee182f535d3bb7e800b` |
| Previous TEST_EXECUTION_SHA, P7 re-pin (historical) | `d39a520dda965981a38f8e1a90ec5135ea5d508e` |
| EVIDENCE_PUBLICATION_SHA (MANIFEST authority) | `af686cd497310f2133eae49caac86428a2a77546` (= TEST_EXECUTION_SHA; pinned in `MANIFEST.json`) |
| Previous TEST_EXECUTION_SHA (historical) | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` (= `EBH7_B6_FINAL_RECONCILIATION_IMPLEMENTATION_SHA`) |
| INDEPENDENT_ACCEPTANCE_BASELINE_SHA | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` (independently accepted tree; not re-accepted at the re-pinned TEST) |
| P03 replay checkout | `github.sha` of the `workflow_dispatch` (default) — recorded per run below |

Historical roles (provenance only): B6-F10 TEST `496016c0cf6cc5cf1f9a29d885677605dd0415d3` / EVIDENCE `06d46537f5f252dbb395e865a33ce6f2475bf7b1`; B5 TEST `4eb7eb1a89f82215d5356aa7d000198e432777b0` / EVIDENCE `96069c09c2ca5a7a3a9586db336716c9430ca1d7`.

## CI gate order (fail-closed)

1. SHA input validation
2. Fetch → checkout replay HEAD
3. Tracked clean tree
4. Immutable git-object digests @ replay HEAD
5. Executable tree identity (full diff + allowlist)
6. MANIFEST pins + dossier digests @ HEAD
7. Environment conformance → MANIFEST pytest profile (single invocation) → `junit.xml`
8. B6-F10 execution attestation (`f10-attestation.json`)
9. **Strict JUnit summary** (`junit-summary.json`) and **skip disposition verification** (`skip-disposition.json`)
10. `meta.txt` finalization (statistics copied from the strict summary; `unknown` + `junit_parse=FAIL` on any parse problem — never zero statistics) → artifact upload → exit status (pytest, F10 attestation, JUnit summary, skip disposition must all be 0)

**No** pre-pytest digest reconcile in the certified checkout.

## Trigger

```powershell
gh workflow run unit-tests.yml --ref development -f profile=ebh7_p3_l3
```

**Correction 2026-12-14 (AFS-W3-22-P72):** `ebh7_p03_replay_head_sha` is NOT a declared `workflow_dispatch` input of `.github/workflows/unit-tests.yml` (inputs: `profile`, `qualification_sha`, `sdd_base_sha`, `ebh7_test_execution_sha`, `ebh7_evidence_publication_sha`, `evol_test_execution_sha`); GitHub rejects a dispatch that passes it. The replay head is always `github.sha` of the dispatched ref, so dispatch on `development` with nothing merged after the digest commit. The sentence below, which offered the input, is kept as history and is superseded.

Optional (superseded, do not use): `-f ebh7_p03_replay_head_sha=<40-char>` for pinned replay audit. For the re-pin replay pass the SHA inputs explicitly (both equal the MANIFEST pins):

```powershell
gh workflow run unit-tests.yml --ref development -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=9d91c8120c83b6de36e1d7f164f78e351ee97002 -f ebh7_evidence_publication_sha=9d91c8120c83b6de36e1d7f164f78e351ee97002
```

## Re-pin to `9d91c8120c` (current M3 candidate - replay PASS, run 51553970662)

`TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `9d91c8120c83b6de36e1d7f164f78e351ee97002` (the M3 candidate 9d91c8120c (merge of #2306; M3 pin pending under OD-AF-51, section 1.8a rule 3); tree `b1a2f70551ae470cf2bfe45be1bf1acf88d32832`, merged 2026-12-24T08:50:13Z; product tree = G2 `ac333eac83a428f0db1f986fe63234cfb826320f`). Dispatched on `development` after the re-pin merged (#2307), passing only the declared inputs. Result: GHA run `51553970662` (workflow_dispatch profile `ebh7_p3_l3`, ref development, job `ebh7-p03-l3-qualification`, replay head `280bb9eb19af1df634258d7ad1ae82231a984025`, AFS-W6-11-P64 re-pin #2307; TEST = EVIDENCE `9d91c8120c83b6de36e1d7f164f78e351ee97002`; conclusion success; artifact `ebh7-p03-l3-9d91c8120c83b6de36e1d7f164f78e351ee97002` digest `sha256:22afb7b62a784627ea5b4b51e85f4f70ed9c6f651b52b19cc85d21b7e28e0dfc`): `meta.txt` qualification_status=COMPLETED_PASS, pytest_exit_code=0, all four `*.exit` files 0 (pytest, junit-summary, f10-attestation, skip-disposition); manifest_pins, immutable_git_objects, immutable_working_tree, executable_tree_identity, git_status_clean PASS; f10_attestation PASS nodes=71 problems=0 (5 verdicts, 0 failed obligations); `junit_summary=PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`; skip_disposition PASS skipped=9 registered=9 problems=0 (nine ACCEPTED_NA dispositions, listed in the replay record). The independent B6 audit verdict PASS (AI auditor; independence ruled by the Operator for this candidate on 2026-12-24, quoted in 'arch_freeze_program/w6_audits/AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md'; formal decision file pending); M3 pin pending under OD-AF-51. B6 acceptance is OPEN.

## Re-pin replay at `026479a835` (historical - PASS, previous pin, run 50872814980)

`TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `026479a835588a281517cf302e390e6770b725bc` (ratified M3, AFS-W7-02; merge of #2274, tree `a3487483837c9bbbac4b5aabcacaf42b5dbca9ac`, ratified by the Operator 2026-12-21T18:07:33Z; product tree = G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`). Dispatched on `development` after the re-pin merged (#2276), passing only the declared inputs. Result: GHA run `50872814980` (workflow_dispatch profile `ebh7_p3_l3`, ref development, job `ebh7-p03-l3-qualification`, replay head `4b1d8d912ffdc69bf80f1b7966f51dd38ced9d3b`, AFS-W7-02 re-pin #2276; TEST = EVIDENCE `026479a835588a281517cf302e390e6770b725bc`; conclusion success; artifact `ebh7-p03-l3-026479a835588a281517cf302e390e6770b725bc` digest `sha256:4db7c408464169bfdb71120a61383c3e6b2e57876368dec3eb1b9f686b617715`): `meta.txt` qualification_status=COMPLETED_PASS, pytest_exit_code=0, all four `*.exit` files 0 (pytest, junit-summary, f10-attestation, skip-disposition); manifest_pins, immutable_git_objects, immutable_working_tree, executable_tree_identity, git_status_clean PASS; f10_attestation PASS nodes=71 problems=0 (5 verdicts, 0 failed obligations); `junit_summary=PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`; skip_disposition PASS skipped=9 registered=9 problems=0 (nine ACCEPTED_NA dispositions, listed in the replay record). The independent B6 audit verdict at this pin is PASS (AFS-W7-02, `../arch_freeze_program/w7_records/AFS_W7_02_B6_M3_VERDICT_RECORD.md`); the auditor's independence at this M3 is ruled by OD-AF-47 ruling 5; B6 acceptance is not declared here. The replay and the audit verdict at this pin are observed at 026479a8, to be repeated at the new M3 (OD-AF-48).

## Re-pin replay at `4ca3faaa6` (historical - PASS, previous pin, run 50340215596)

`TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `4ca3faaa6c935424ecfb4ac027ae6222317cb412` (M3', AFS-W6-11 after AFS-W7-02 correction #2198; product tree = G2 `bcb445293091656b47c22d6589b23398c0c23666`, executable diff vs M3 `26e8fa20c` only the relocated `campaign_b_omega` test files). Dispatched on `development` after the re-pin merged (#2199), passing only the declared inputs. Result: GHA run `50340215596` (workflow_dispatch profile `ebh7_p3_l3`, ref development, replay head `151951fdf63656ed4284ad35933b50484560b327`, AFS-W6-11 MANIFEST re-pin #2199; TEST = EVIDENCE `4ca3faaa6c935424ecfb4ac027ae6222317cb412`; conclusion success): `RESULT=PASS (B5-F01)`; manifest_pins, immutable_git_objects, immutable_working_tree, executable_tree_identity, git_status_clean PASS; f10_attestation PASS nodes=71 problems=0; `junit_summary=PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`; skip_disposition PASS skipped=9 registered=9 problems=0.

## Re-pin replay at `26e8fa20c` (historical - PASS, previous pin, run 50301552995)

`TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` (M3 candidate, AFS-W6-11; product tree = G2 `bcb445293091656b47c22d6589b23398c0c23666`, `git diff` over intergrax/, agents/, applications/, scripts/, .github/, pyproject.toml, uv.lock empty). Run `50299029977` at the candidate failed only B5-F01 (MANIFEST pinned G2''); the re-pin fixes that cause. Dispatched on `development` after the re-pin merged (#2191), passing only declared inputs. Result: GHA run `50301552995` (replay head `e3d934be70669dfabcdd59e0f67120f329d92a98`, AFS-W6-11 MANIFEST re-pin #2191; TEST = EVIDENCE `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0`): `RESULT=PASS (B5-F01)`; manifest_pins, immutable_git_objects, immutable_working_tree, executable_tree_identity, git_status_clean PASS; f10_attestation PASS nodes=71 problems=0; `junit_summary=PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`; skip_disposition PASS skipped=9 registered=9 problems=0.

## Re-pin replay at `bcb445293` (historical - PASS, previous pin)

`TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `bcb445293091656b47c22d6589b23398c0c23666`. GHA run `50294046843` (replay head `39a55afc12c8a1659fc1742a0f6d43e5dae1c345` = G2 tree plus qualification docs from development `0f843292`): 757 passed, 9 skipped, 0 failed (JUnit 766 tests). Supersedes the failed run `50285553151` (DF-035).

## Re-pin replay at `c8a23ad9e` (historical - PASS, previous pin)

`TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `c8a23ad9edbd186088d5b327c199b8bb560aec48`. One `workflow_dispatch` of `unit-tests.yml` (`profile=ebh7_p3_l3`) on `development` after the AFS-W3-22-P3 pin commit #2096 merged. Job `ebh7-p03-l3-qualification` succeeded.

| Field | Value |
| --- | --- |
| **Run ID** | `49549403947` |
| **URL** | https://github.com/jakbuczarnecki/intergrax/actions/runs/49549403947 |
| **Workflow SHA / replay checkout** | `540e7c50e5583e517553d113e751054807c972ce` (= `actual_head_sha`; pin commit #2096) |
| Run window | 2026-12-15T13:19:41Z to 13:23:47Z (attempt 1) |
| Pytest | `756 passed, 9 skipped, 1 warning in 214.82s (0:03:34)`, exit 0 |
| JUnit summary (strict) | PASS: tests=765 passed=756 failed=0 errors=0 skipped=9 xfailed=0 |
| F10 attestation | PASS nodes=71 problems=0 |
| Skip disposition | PASS records=9 unregistered=0 stale=0 |
| Immutable checks | git objects, B5-F02 executable tree identity, B5-F01 MANIFEST pins: RESULT=PASS |
| Artifact | `ebh7-p03-l3-c8a23ad9edbd186088d5b327c199b8bb560aec48` (junit.xml, junit-summary.json, f10-attestation.json, executable-identity.txt, meta.txt) |

## Re-pin replay at `6751dafef` (historical - FAILED, not a B6 PASS)

`TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `6751dafefa564812cd8720680385490ee3d5c224`. run `49533191999` FAILED: failed at B5-F02 executable tree identity; pytest not executed; #2086 changed tests/unit/qualification/test_eder_p27_register_edits.py between S and the replay head.

## Re-pin replay at `2c8ca9263` (historical - FAILED, not a B6 PASS)

`TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `2c8ca926322d26e90dcb1ee182f535d3bb7e800b`. run `49525869595` FAILED: 2 failed / 754 passed / 9 skipped; EBH7_MECHANISM_UNIQUE_COUNT 239 vs registry 240 in assert_ebh7_mechanism_registry_integrity, fixed by #2084 (6751dafef).

## Re-pin replay at `d39a520dd` (historical - FAILED, not a B6 PASS)

One `workflow_dispatch` of `unit-tests.yml` (`profile=ebh7_p3_l3`, TEST and EVIDENCE inputs `d39a520dda965981a38f8e1a90ec5135ea5d508e`) was made after the W1' PR merged. It failed. **This run is not a B6 PASS and not evidence of a green L3.**

| Field | Value |
| --- | --- |
| **Run ID** | `43738431866` |
| **URL** | https://github.com/jakbuczarnecki/intergrax/actions/runs/43738431866 |
| **Trigger** | `workflow_dispatch` · `profile=ebh7_p3_l3` · TEST and EVIDENCE inputs `d39a520dda965981a38f8e1a90ec5135ea5d508e` |
| **Workflow SHA / replay checkout** | `8115de877249e9a4a62d1c2390513690bc082cd2` (= `actual_head_sha`; the W1' merge, PR #586) |
| **Executable tree identity** | PASS — 13 changed paths between TEST and replay head, all allowlisted |
| **Immutable digests** | git-objects PASS · MANIFEST pins PASS · working-tree digests PASS · clean tracked tree PASS |
| **Pytest** | MANIFEST L3 profile · `2 failed, 720 passed, 9 skipped in 149.26s`; `meta.txt` records `pytest_exit_code=UNKNOWN` |
| **JUnit (`junit.xml`)** | not summarised: strict summary `junit_summary=FAIL` — `duplicate testcase (repeated statistics): tests/unit/runtime/architecture/test_ee_final_arch_owner_uniqueness.py::test_ee_final_arch_owner_matrix_documented`; `meta.txt` therefore has `junit_parse=FAIL` and every `junit_*` count `unknown` (by design, never zero) |
| **F10 execution attestation** | `f10_attestation=PASS nodes=70 problems=0` (exit 0); the computed disposition line of that artifact is not a B6 PASS |
| **Skip disposition** | `skip_disposition=FAIL` — not produced because the strict JUnit summary failed; `skip-disposition.json` is not part of the artifact |
| **Job conclusion** | `ebh7-p03-l3-qualification` = failure · run conclusion `failure` |
| **Artifact** | `ebh7-p03-l3-d39a520dda965981a38f8e1a90ec5135ea5d508e` |

Failures (pytest `FAILED` lines):

1. `tests/qualification/ebh_7/test_ebh_7_b6_f10_c4_041k_entries_gates.py::test_f10_c4_041k_removing_the_entries_reopens_exactly_the_three_paths`
2. `tests/qualification/ebh_7/test_ebh_7_b6_f10_c4_041o_entries_gates.py::test_f10_c4_041o_removing_the_entries_reopens_exactly_the_three_paths`

Cause: test defects (reported by the D1 session of the platform audit; the appended paths of the two tests are already inside the F10 range at the re-pinned `d39a520dd`), fixed in the test tree by T-IGX-041-Q (PR #593, merge `969cbd964`) after this run. The duplicate JUnit testcase comes from the MANIFEST command: it names the node `tests/unit/runtime/architecture/test_ee_final_arch_owner_uniqueness.py::test_ee_final_arch_owner_matrix_documented` and, separately, its whole file; the strict parser refuses repeated testcase statistics.

Operator condition (`DELEGATION-PDC-LOOP2`): no re-run of the replay and no new pin. This record therefore states the result as it is. The earlier replays below, including the P6 run `43576897070` (6 failed / 619 passed / 9 skipped, MANIFEST `historical_replays`), stay as recorded.

Artifact SHA-256 (as downloaded):

| File | SHA-256 |
| --- | --- |
| `junit.xml` | `b361b5f93600d1186d45077da43c6102a40acb7a5b979d4fd86c70081fc5104e` |
| `meta.txt` | `54b5475cd4632d6ae588c4c9f51b7ef9ca249b29d3c6698e007a71be99cf5246` |
| `junit-summary.json` | `56ec968a57265ea1105b2156eeb1a936bc402b5b959e573200ffb6b5762d8df4` |
| `f10-attestation.json` | `e480d4e6849c0ae812bf5fc4978697da544ba2f8a31ae725e508c7733b4babf7` |
| `pytest.log` | `7b7a4e71e70a3955fa8485a0eca964f7daf4ab96b3770fbd187a314d697a77e0` |

Raw artifacts are not committed; only SHA-256 values are recorded, as for run `41238620036`.

## Previous final reconciliation run (historical — superseded as current by the re-pin)

| Field | Value |
| --- | --- |
| **Run ID** | `41238620036` |
| **URL** | https://github.com/jakbuczarnecki/intergrax/actions/runs/41238620036 |
| **Trigger** | `workflow_dispatch` · `profile=ebh7_p3_l3` (default SHA inputs = MANIFEST pins) |
| **TEST_EXECUTION_SHA** | `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` |
| **EVIDENCE_PUBLICATION_SHA** | `f30a90a14910afe8583081cab3b2e39480988c17` |
| **Workflow SHA / replay checkout** | `73965c2eb3533dfb11ba5c57697316377f956bdd` (= `actual_head_sha`) |
| **Executable tree identity** | PASS — `git diff --name-only TEST..replay` = 17 paths, all allowlisted (docs / `.github/` / B5 meta-gate files); no `intergrax/`, `agents/`, `applications/` change |
| **Immutable digests** | git-objects @ replay HEAD PASS · MANIFEST pins PASS · working-tree digests PASS · clean tracked tree PASS |
| **Pytest** | MANIFEST L3 profile (full `tests/qualification/ebh_7/`) · exit **0** · `625 passed, 9 skipped` |
| **JUnit (`junit.xml`, root `<testsuites>`, 1 suite)** | **634** tests = **625 passed · 0 failed · 0 errors · 9 skipped · 0 xfailed** — values read from the file by the strict parser (`meta.txt`: `junit_parse=PASS junit_tests=634 junit_passed=625 junit_failed=0 junit_errors=0 junit_skipped=9 junit_xfailed=0 junit_f07_operational_gate_nodes=8`); cross-checked with an independent raw XML read |
| **F10 execution attestation** | `f10_attestation=PASS nodes=56 problems=0` · C1–C5 PASS · disposition `EBH-7 — B6-F10 NORMATIVELY QUALIFIED / READY FOR INDEPENDENT B6 ACCEPTANCE` (computed; not B6 PASS) |
| **Skip disposition** | `skip_disposition=PASS skipped=9 registered=9 problems=0` — 0 unregistered, 0 stale; every evidence node PASS in this JUnit — [`EBH_7_SKIP_DISPOSITION_REGISTER.md`](EBH_7_SKIP_DISPOSITION_REGISTER.md) |
| **Job conclusion** | `ebh7-p03-l3-qualification` = success · run conclusion `success` |
| **Artifact** | `ebh7-p03-l3-dc18e36d971c93c8f631fbc86f73149d1b81b4d7` (retention 90 days) |

Artifact SHA-256 (as downloaded):

| File | SHA-256 |
| --- | --- |
| `junit.xml` | `15f1d0b891df996c5ef5c3866276ca9455e7f3ba1c22753249449b140bd8b158` |
| `meta.txt` | `cdcf9ebb1339f2959a5b02375daa8a44771dd9df229e0630b0b8a9284f93dcb8` |
| `junit-summary.json` | `e3538ae5c7bab895a17a45549a21e74cf89c44e22f4967ffde22ecec6092793e` |
| `skip-disposition.json` | `b0ae4d507eef951b5b0c1e193ed39d251ee82cf1297869701ef5042e2f206d3f` |
| `f10-attestation.json` | `8cbcdc47a050bd3451e7f4510f91555614ba5636ab833a17bc8036245e79c191` |
| `pytest.log` | `9ca786012c00af406ba84d7f4a9cbb4b62a094a88006c77d70369e64e116c663` |

Delta vs historical run `41231430749`: +44 tests (new gates `test_ebh_7_b6_junit_skip_disposition_gates.py`), same nine skips, `meta.txt` statistics now correct (`junit_tests=634`, previously `0`).

## Historical runs (provenance — not current)

| Run | Checkout | TEST | Result | Disposition |
| --- | --- | --- | --- | --- |
| `41231430749` (B6-F10 certification) | `e6ff57b13848f70c964ab141cba5bd89b50e8315` | `496016c0cf6cc5cf1f9a29d885677605dd0415d3` | JUnit **590** tests: **581 passed / 9 skipped / 0 failed**; exit 0; F10 attestation `PASS nodes=56 problems=0`; executable identity PASS; immutable git objects PASS; job success | Valid F10 certification replay. Metadata defect: `meta.txt` `junit_tests=0` (+ `f07_log_lines` printed twice) — pytest exit code and JUnit were authoritative; fixed in TEST `dc18e36d9`. Skips: all nine dispositioned in `EBH_7_SKIP_DISPOSITION_REGISTER.md` against this run's `junit.xml` |
| `41227765200` | `c1dc4f838d172d7624ecdec306854ab652f4a348` | `74e2191dd4eaad544b2146f505fe691d459997b3` | 579 passed / 3 failed | Superseded — clean-checkout defects (B6-F10-P03-DIRTY-TREE), fixed in TEST `496016c0c` |
| `41214574614` (B5) | `210accb224aad276a472307c8fefe3798bd44f10` | `4eb7eb1a89f82215d5356aa7d000198e432777b0` | 195 passed; `tests/qualification/ebh_7/` shadowed by member-file arguments (B6-F10-P03-PROFILE-SHADOW) | Historical B5 only |
| `41212701986` | — | — | Digest reconcile mutated dossier before verify | **Invalid** — do not cite |

## Non-claims

B6 PASS, `INDEPENDENT_ACCEPTANCE_BASELINE_SHA`, OD-EBH7-08, parent CLOSED, global FRZ PASS.
