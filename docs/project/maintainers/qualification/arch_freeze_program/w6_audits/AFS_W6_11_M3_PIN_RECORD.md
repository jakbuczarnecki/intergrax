# AFS-W6-11 M3 pin record (proposal for AFS-W6-12)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-11). Status: PROPOSAL. The replay result (section 5) is recorded (PASS); the independent B6 verdict (section 6) is PASS WITH CONDITIONS, condition (c) open for the Operator. M3 is not pinned until the Operator confirms it in AFS-W6-12. `ARCH_FREEZE_SHA_LADDER.md` is Operator-reserved and is not edited here.

## 1. Candidate

- M3 = `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` (development head after #2189, "AFS-W2-03: apply final EDER dispositions (572 rows) and rulings record").
- Planned: FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA = M3.
- The EBH-7 MANIFEST was re-pinned to M3 in PR #2191 (merge `e3d934be70669dfabcdd59e0f67120f329d92a98`, one commit after M3, MANIFEST only).

## 2. Product tree equals G2

G2 = `bcb445293091656b47c22d6589b23398c0c23666`.

Command (run in a worktree at `e3d934be70`, which contains both SHAs):

```text
git diff --stat bcb445293091656b47c22d6589b23398c0c23666 26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0 -- intergrax agents applications scripts .github pyproject.toml uv.lock
```

Result: empty output, exit 0 (`git diff --quiet` also exit 0).

Per-path tree/blob hashes (`git rev-parse <sha>:<path>`):

| Path | G2 | M3 | Equal |
|---|---|---|---|
| `intergrax` | `02b7b71fc6c88a3b25dd8f8eb8a1c97934b22fc1` | `02b7b71fc6c88a3b25dd8f8eb8a1c97934b22fc1` | yes |
| `agents` | `27a7d1329c4acefdae62175b6505c04c3beb2bf1` | `27a7d1329c4acefdae62175b6505c04c3beb2bf1` | yes |
| `applications` | `092fbb7dac86e158e77b08fbc525124e80a9bfd6` | `092fbb7dac86e158e77b08fbc525124e80a9bfd6` | yes |
| `scripts` | `0451e3ca1ea54b16a79ab784e6cc096af94132c4` | `0451e3ca1ea54b16a79ab784e6cc096af94132c4` | yes |
| `.github` | `9bde155f01fa81c4da6532fd7e8934d0b8562ed5` | `9bde155f01fa81c4da6532fd7e8934d0b8562ed5` | yes |
| `pyproject.toml` | `761001476f5750d6a70cf78686f87c6473ed028e` | `761001476f5750d6a70cf78686f87c6473ed028e` | yes |
| `uv.lock` | `940e099a9cd86afe7eb53ef2c9b97b7b1ee5444d` | `940e099a9cd86afe7eb53ef2c9b97b7b1ee5444d` | yes |

Mechanical proof (verbatim from `.tmp/proof/w6-11-b6/g2-m3-product-tree.txt`):

```text
$ git diff --quiet bcb445293091656b47c22d6589b23398c0c23666 26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0 -- intergrax agents applications scripts .github pyproject.toml uv.lock; echo exit=$?
exit=0
intergrax G2=02b7b71fc6c88a3b25dd8f8eb8a1c97934b22fc1 M3=02b7b71fc6c88a3b25dd8f8eb8a1c97934b22fc1
agents G2=27a7d1329c4acefdae62175b6505c04c3beb2bf1 M3=27a7d1329c4acefdae62175b6505c04c3beb2bf1
applications G2=092fbb7dac86e158e77b08fbc525124e80a9bfd6 M3=092fbb7dac86e158e77b08fbc525124e80a9bfd6
scripts G2=0451e3ca1ea54b16a79ab784e6cc096af94132c4 M3=0451e3ca1ea54b16a79ab784e6cc096af94132c4
.github G2=9bde155f01fa81c4da6532fd7e8934d0b8562ed5 M3=9bde155f01fa81c4da6532fd7e8934d0b8562ed5
pyproject.toml G2=761001476f5750d6a70cf78686f87c6473ed028e M3=761001476f5750d6a70cf78686f87c6473ed028e
uv.lock G2=940e099a9cd86afe7eb53ef2c9b97b7b1ee5444d M3=940e099a9cd86afe7eb53ef2c9b97b7b1ee5444d
```

Root trees differ, as expected: `G2^{tree}` = `bd817062afc0ebf386374893b38ecc1d179f96b0`, `M3^{tree}` = `8f1202192c977a65f2ad7c0bc276b57ca2d8655e` (documentation and tests changed since G2; the product paths above are identical).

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
- DF-036: the 3 tracked-suite reds (`test_wf_campaign_b_tenant_bridge.py`, `test_ebh7_ten_e2e_14_backend_switch_preserves_tenant`, `test_ebh7_xdm_016_vbn_composition_factory_behavioral`) are ENV, proven with extras `dev-ci` and `dev-ci-rag` (2 passed, 1 passed, 1 passed; see `AFS_W6_11_PRECONDITIONS.md` section 3). The M3 run environment must be synced with both extras, otherwise they remain known-red ENV.

Result: the known-red set contains only ENV/OUT rows. No open FIX row and no EXPECTED-RED-UNTIL row found; nothing to report.

## 5. Replay (V-RUN)

EBH-7 L3 replay at M3, GitHub Actions run 50301552995.

| Field | Value |
|---|---|
| Run id | 50301552995 |
| Conclusion | success |
| P03_REPLAY_HEAD_SHA (replay head) | `e3d934be70669dfabcdd59e0f67120f329d92a98` (AFS-W6-11 MANIFEST re-pin, #2191) |
| TEST_EXECUTION_SHA = EVIDENCE_PUBLICATION_SHA | `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` (M3) |
| Result line | `RESULT=PASS (B5-F01)` |
| Pin and identity checks | manifest_pins=PASS; immutable_git_objects=PASS; immutable_working_tree=PASS; executable_tree_identity=PASS; git_status_clean=PASS |
| F10 attestation | PASS nodes=71 problems=0 |
| JUnit | PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0 |
| Skip disposition | PASS skipped=9 registered=9 problems=0 |
| Known-red observed | none (failed=0, errors=0) |

Records updated with this result: `ebh_7_p03_independent_replay/MANIFEST.json` (`pytest_profile.last_replay`, role `AFS_W6_11_M3_REPLAY`, status PASS), `L3_REPLAY_RECORD.md`, `EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md`, `B6_EVIDENCE_CONSISTENCY_MATRIX.md`, `../EBH_7_SHA_LADDER.md`; `ARTIFACT_DIGESTS.json` re-rendered.

## 6. Independent B6 (V-AUD)

Auditor: a read-only reviewer sub-agent that did not produce the evidence (distinct from planner, implementer, executor and signer). Verdict: **PASS WITH CONDITIONS** at `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0`. Audit record: `AFS_W6_11_B6_INDEPENDENT_AUDIT.md` (this folder).

The auditor checked every gate in the full log of run 50301552995. Findings:

- F10 is NORMATIVELY QUALIFIED: C1 32 = 30 PASS + 2 N/A; C2 43/43; C3 105 = 99 PASS + 6 N/A; C4 11/11; C5 3/3.
- Closure audit matrix: OPEN_FINDING 0.
- Blocker register: 0 open.
- Known-red: 37 FIXED, 8 PROVEN-ENV, 1 OUT; no EXPECTED-RED-UNTIL.

| Condition | Status |
|---|---|
| (a) mechanical G2 = M3 product-tree check | MET by the evidence block in section 2 |
| (b) record run 50301552995 in MANIFEST `last_replay`, `L3_REPLAY_RECORD.md`, `B6_EVIDENCE_CONSISTENCY_MATRIX.md` and sections 5 and 6 of this record | MET by this PR |
| (c) "no FIX row" read as "no open FIX row" (all 37 FIX rows are FIXED) | OPEN: needs explicit Operator acceptance in AFS-W6-12 |

## 7. DF-044 note

Local R17 (`render_ebh7_f10_normative_matrix.py --check`) printing STALE at development heads is the HEAD-versus-pin identity diff diagnosed in #2190: `executable_identity_violations` diffs the pinned TEST_EXECUTION_SHA against HEAD. It is not platform-dependent rendering. At M3 it is resolved, because the MANIFEST pin is now M3 (#2191) and the diff against M3 has no violations on product paths (section 2).

## 8. Open items for AFS-W6-12

1. Operator acceptance of condition (c) (section 6).
2. Operator confirmation of M3 and the ladder row (reserved to the Operator).
