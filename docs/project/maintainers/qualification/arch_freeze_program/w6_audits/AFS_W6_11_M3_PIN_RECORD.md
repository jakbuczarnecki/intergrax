**Superseded 2026-12-24 (AFS-W7-01-R2): the current M3 pin record is [`AFS_W6_11_M3_PIN_RECORD_G6.md`](AFS_W6_11_M3_PIN_RECORD_G6.md); this file is history.**

# AFS-W6-11 M3' pin record (proposal for AFS-W6-12)

**Update 2026-12-24 (AFS-W6-11-P68): the current EBH-7 pin is the M3 candidate `9d91c8120c83b6de36e1d7f164f78e351ee97002` (merge of #2306); it is not pinned as M3 and not ratified. L3 replay at that candidate: run 51553970662 PASS. Status: independent B6 audit verdict PASS (AI auditor; independence ruled by the Operator for this candidate on 2026-12-24, quoted in 'AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md'; formal decision file pending); M3 pin pending under OD-AF-51. B6 acceptance is not declared. The paragraphs below are kept as dated history.**

**Update 2026-12-21 (AFS-W7-02): this record describes M3' `4ca3faaa6c935424ecfb4ac027ae6222317cb412`, which is no longer the current pin. The current EBH-7 pin is the Operator-ratified M3 `026479a835588a281517cf302e390e6770b725bc` (OD-AF-46, 2026-12-21T18:07:33Z; product tree = G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`). L3 replay at that M3: run 50872814980 PASS. Independent B6 audit verdict at that M3: PASS (`../w7_records/AFS_W7_02_B6_M3_VERDICT_RECORD.md`). Auditor independence at that M3: ruled by OD-AF-47 ruling 5 (`docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`); B6 acceptance at that M3 is not declared by this record (what that M3 shows is observed at 026479a8, to be repeated at the new M3, OD-AF-48); the rulings named in this record covered earlier pins only. The text below is kept as dated history (2026-12-18).**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-11). Status: PROPOSAL pending the Operator decision (AFS-W6-12, OD-AF-14A). Re-bound from M3 = `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` to M3' = `4ca3faaa6c935424ecfb4ac027ae6222317cb412` after the Operator-approved post-M3 correction #2198 (history in section 9). The replay at M3' (section 5) is PASS; the independent B6 verdict at M3' (section 6) is PASS WITH CONDITIONS, condition (d) open for the Operator. M3' is not pinned until the Operator decides in AFS-W6-12. `ARCH_FREEZE_SHA_LADDER.md` is Operator-reserved and is not edited here.

## 1. Candidate

- M3' = `4ca3faaa6c935424ecfb4ac027ae6222317cb412` (development head after #2198, "AFS-W7-02: relocate campaign_b_omega runner under enterprise_campaign").
- Planned: FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA = M3'.
- The EBH-7 MANIFEST was re-pinned to M3' in PR #2199 (merge `151951fdf63656ed4284ad35933b50484560b327`, one commit after M3', records only).
- Reason for M3' over M3: the #2168 UNMAPPED suite and the unclassified governance-fast red at M3 (I-8) were repaired by #2198; returned to W6 per I-2. Executable diff M3 -> M3' = 3 files under `tests/` and the relocated runner only (see section 2).

## 2. Product tree equals G2

G2 = `bcb445293091656b47c22d6589b23398c0c23666`.

Mechanical proof (verbatim from `.tmp/proof/w6-11-b6-m3prime/tree_identity_quiet.txt`, fail-closed form):

```text
cmd: git diff --quiet bcb445293091656b47c22d6589b23398c0c23666 4ca3faaa6c935424ecfb4ac027ae6222317cb412 -- intergrax agents applications scripts .github pyproject.toml uv.lock
exit=0
```

Supporting evidence (verbatim from `.tmp/proof/w6-11-b6-m3prime/tree_identity.txt`):

```text
cmd: git diff --stat bcb445293091656b47c22d6589b23398c0c23666 4ca3faaa6c935424ecfb4ac027ae6222317cb412 -- intergrax agents applications scripts .github pyproject.toml uv.lock
exit=0
cmd: git diff --stat 26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0 4ca3faaa6c935424ecfb4ac027ae6222317cb412 -- intergrax agents applications scripts tests .github pyproject.toml uv.lock
 .../{ => enterprise_campaign}/campaign_b_omega/__init__.py              | 0
 .../{ => enterprise_campaign}/campaign_b_omega/run_campaign_b_omega.py  | 2 +-
 tests/unit/campaign_b/test_campaign_b_omega_manifest.py                 | 2 +-
 3 files changed, 2 insertions(+), 2 deletions(-)
```

Product paths (`intergrax`, `agents`, `applications`, `scripts`, `.github`, `pyproject.toml`, `uv.lock`) at M3' are identical to G2 (empty diff, `git diff --quiet` exit 0). The M3 -> M3' executable diff is 3 files (the relocated `campaign_b_omega` runner files and one test). The tree identity evidence file also records `ancestor_G2_M3p=0` (G2 is an ancestor of M3').

## 3. Dependencies

Depends of AFS-W6-11 and the closing record on development:

| Dependency | Closing PR / record |
|---|---|
| AFS-W6-04 | #2153 (replay counter record), #2161 (independent verdict) |
| AFS-W5-01 | #2140 (merge `64e1e6d55e`) |
| AFS-W5-03 | #2131 (merge `d23b1af339`) |
| AFS-W5-04 | `4adf0d39e8` (PT-D10 checklist split; PT-FRZ-RR amendment records in `arch_freeze_program/`) |
| AFS-W5-06 | #2143 (merge `fd023764a4`), `AFS_W5_06_MATRIX_ATTESTATION.md` |
| AFS-W2-02 (D01, D05, D07) | #1646 (documentation batch closure at current development), earlier #1453, #1582, #1603, #1604 |
| AFS-W6-02 | #2180 (Campaign B independent audit verdict, PASS WITH CONDITIONS) |
| AFS-W6-10 | #2186 (digest-only manifest, DF-040..DF-043) |
| AFS-W6-09 | #2156 (tree identity probe) |
| AFS-W5-12 | #1537 (verification record for the pre-pin decision rows) |
| AFS-W2-03 | #2189 (merge `26e8fa20c6`; proposals #2181-#2185) |
| soft: AFS-W6-05 | #2163 (record), #2166 (independent verdict) |
| soft: AFS-W6-06 | #2157 (package), #2164 (independent verdict) |
| soft: AFS-W6-01 | #2168, #2176, #2188 (omega run set; W19 PASS, W18 covered) |

Note: DF-035 (stale F10 matrix) was re-rendered in #2187 (F10 PASS on G2); preconditions are in `AFS_W6_11_PRECONDITIONS.md`.

## 4. Known-red set

Source: `known_red_register.v1.json` (46 rows) and `KNOWN_RED_REGISTER.md`.

| Disposition | Status / red_class | Rows |
|---|---|---|
| FIX | FIXED | 37 |
| ENV | PROVEN-ENV (env_proof PROVEN_HERE) | 8 (KR-01, 02, 05, 21, 22, 25, 29, 30) |
| ENV | OUT (KR-12, Operator decision AF-PKG2-KR-43) | 1 |
| UNKNOWN | - | 0 |

- Open FIX rows: 0 (all 37 FIX rows are FIXED). red_class counts: FIXED 37, PROVEN-ENV 8, OUT 1; no FIX-OPEN or PENDING-ENV.
- EXPECTED-RED-UNTIL rows: 0. The string occurs only as a class definition in the JSON legend and in the class description in `KNOWN_RED_REGISTER.md`; no row carries it.
- DF-036: the 3 tracked-suite reds (`test_wf_campaign_b_tenant_bridge.py`, `test_ebh7_ten_e2e_14_backend_switch_preserves_tenant`, `test_ebh7_xdm_016_vbn_composition_factory_behavioral`) are ENV, proven with extras `dev-ci` and `dev-ci-rag` (2 passed, 1 passed, 1 passed; see `AFS_W6_11_PRECONDITIONS.md` section 3). The run environment must be synced with both extras, otherwise they remain known-red ENV.

Result: the known-red set contains only ENV/OUT rows. No open FIX row and no EXPECTED-RED-UNTIL row found; nothing to report.

## 5. Replay (V-RUN)

EBH-7 L3 replay at M3', GitHub Actions run 50340215596.

| Field | Value |
|---|---|
| Run id | 50340215596 |
| Workflow / ref | `workflow_dispatch`, profile `ebh7_p3_l3`, ref `development` |
| Conclusion | success |
| P03_REPLAY_HEAD_SHA (replay head) | `151951fdf63656ed4284ad35933b50484560b327` (AFS-W6-11 MANIFEST re-pin to M3', #2199) |
| TEST_EXECUTION_SHA = EVIDENCE_PUBLICATION_SHA | `4ca3faaa6c935424ecfb4ac027ae6222317cb412` (M3') |
| Result line | `RESULT=PASS (B5-F01)` |
| Pin and identity checks | manifest_pins=PASS; immutable_git_objects=PASS; immutable_working_tree=PASS; executable_tree_identity=PASS; git_status_clean=PASS |
| F10 attestation | PASS nodes=71 problems=0 |
| JUnit | PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0 |
| Skip disposition | PASS skipped=9 registered=9 problems=0 |
| Known-red observed | none (failed=0, errors=0) |

The full run log is `.tmp/proof/w6-11-b6-m3prime/run-50340215596.log` (outside Git). FULL profile at M3': run 50333804756, success (gate-closeout success).

Records updated with this result: `ebh_7_p03_independent_replay/MANIFEST.json` (`pytest_profile.last_replay`, role `AFS_W6_11_M3PRIME_REPLAY`, status PASS; the M3 run 50301552995 stays in `historical_replays`), `L3_REPLAY_RECORD.md`, `EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md`, `B6_EVIDENCE_CONSISTENCY_MATRIX.md`, `../EBH_7_SHA_LADDER.md` (TEST_EXECUTION_SHA row); `ARTIFACT_DIGESTS.json` re-rendered.

## 6. Independent B6 (V-AUD)

Auditor: a read-only reviewer sub-agent (tools Read, Grep, Glob only) that did not produce the evidence (distinct from planner, implementer, executor and signer). Verdict: **PASS WITH CONDITIONS** at `4ca3faaa6c935424ecfb4ac027ae6222317cb412`. Verdict file, verbatim: `AFS_W6_11_B6_AUDIT_VERDICT_M3PRIME.md` (this folder). Tree-identity evidence: section 2 (`git diff --quiet` exit 0).

The auditor read the full log of run 50340215596 and the records at the replay head. Findings:

- F10 is NORMATIVELY QUALIFIED at 4ca3faaa: C1 32 = 30 PASS + 2 N/A; C2 43/43; C3 105 = 99 PASS + 6 N/A; C4 11/11; C5 3/3.
- Closure audit matrix: OPEN_FINDING 0. Blocker register: 0 open RPL.
- Known-red: 46 rows = 37 FIXED, 8 PROVEN-ENV, 1 OUT; no FIX-OPEN, PENDING-ENV, UNKNOWN or EXPECTED-RED-UNTIL.

| Condition | Status |
|---|---|
| (a) mechanical G2 = M3' product-tree check | MET (section 2) |
| (b') record run 50340215596 in MANIFEST `last_replay`, `L3_REPLAY_RECORD.md`, `B6_EVIDENCE_CONSISTENCY_MATRIX.md` and this pin record re-bound to M3' | MET by this PR |
| (c) "no FIX row" read as "no open FIX row" | MET by OD-AF-14 point 2 (SHA-independent) |
| (d) Operator decision superseding OD-AF-14 point 1 for M3' and extending point 3 (R-W6-03-F03) to this audit | OPEN: reserved, AFS-W6-12 (OD-AF-14A) |

## 7. DF-044 note

Local R17 (`render_ebh7_f10_normative_matrix.py --check`) printing STALE at development heads is the HEAD-versus-pin identity diff diagnosed in #2190: `executable_identity_violations` diffs the pinned TEST_EXECUTION_SHA against HEAD. At M3' it is resolved, because the MANIFEST pin is M3' (#2199) and the diff against M3' has no violations on product paths (section 2).

## 8. Open items for AFS-W6-12

1. Operator decision (d) (section 6): OD-AF-14A.
2. Operator confirmation of M3' and the ladder rows (reserved to the Operator).

## 9. History: M3 = 26e8fa20 (superseded)

- M3 = `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0`; product tree = G2 (`git diff --quiet` exit 0); MANIFEST re-pin #2191 (merge `e3d934be70669dfabcdd59e0f67120f329d92a98`).
- Replay: run 50301552995, success, 766 tests / 757 passed / 0 failed / 0 errors / 9 skipped; independent B6 verdict PASS WITH CONDITIONS (`AFS_W6_11_B6_INDEPENDENT_AUDIT.md`).
- Recorded by #2192; decided by OD-AF-14 (#2194), whose point 1 is superseded for M3' by OD-AF-14A.
- Superseded by M3' because of #2168 UNMAPPED suite and the unclassified governance-fast red at M3 (I-8), repaired by #2198.
