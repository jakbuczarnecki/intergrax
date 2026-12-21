# AFS-W7-05 FRZ-FRZ-11 / FRZ-AUD-01..10 audit re-issue record at M3 (026479a8)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W7-05, scope "FRZ-11; AUD-01..AUD-10")

This record is evidence only. It states no verdict and changes no row status; an independent audit judges the rows. Re-issued 2026-12-21 for M3. The text issued for `aabbddf4` follows in the last section, kept as superseded history.

## Pin

Qualification SHA: M3 = FCS = `026479a835588a281517cf302e390e6770b725bc` (Operator ratification, chat 2026-12-21T18:07:33Z: "Ratyfikuję FCS = M3"; it does not cover ENTRY or CLOSED). This record covers that SHA only. Nothing in the `aabbddf4` section carries over to it.

## Rows in scope

Checklist: `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`. The status column is copied from the checklist as recorded and is not changed here.

| Row | Checklist subject | Checklist status as recorded |
| --- | --- | --- |
| FRZ-FRZ-11 | ENT-AUDIT-X independently CLOSED | PASS - SCOPED |
| FRZ-AUD-01 | full-platform enterprise audit runner exists | PASS |
| FRZ-AUD-02 | audit checks are modular and contract-driven | PASS |
| FRZ-AUD-03 | audit coverage maps frozen enterprise invariants / FRZ families | PASS |
| FRZ-AUD-04 | machine-readable and human-readable reports generated | PASS |
| FRZ-AUD-05 | every report attributable to exact repository SHA | PASS |
| FRZ-AUD-06 | baseline-vs-current drift comparison exists | PASS |
| FRZ-AUD-07 | new/resolved/regressed/unchanged findings distinguished | PASS |
| FRZ-AUD-08 | deterministic machine-readable exit status | PASS |
| FRZ-AUD-09 | full/freeze/changed-since audit modes or equivalent exist | PASS |
| FRZ-AUD-10 | post-freeze scenario-wave audit policy enforceable (OD-ENT-02) | PASS - COMPENSATING (SCOPED) |

## Evidence at M3

All GitHub Actions runs are on head `026479a835588a281517cf302e390e6770b725bc`.

| Evidence | Reference | Result |
| --- | --- | --- |
| Enterprise audit FULL (ENT-AUDIT) | run 50854181566 | success; status PASS, exit 0, mode FULL, coverage FULL, certifying run, 91 planned / 91 executed / 0 skipped, baseline `38db01540ecb797108ae6d9a054f23205f96f675`; report json sha256 `d6e650dab2009be8b5c015f7239dfe83a2f0ae1822600e8fe7155755f88524a9`, md sha256 `29ff7a62a0105d2a739be0d05e00cf7fdd360f30426e17745fe912d180c6e5f6` |
| FREEZE run 1 | run 50854187977 | success; certifying, 91 / 91 / 0, report SHA = M3, baseline `38db01540ecb797108ae6d9a054f23205f96f675` |
| FREEZE run 2 | run 50868502521 | success (read 2026-12-21 with `gh run view` and the artifacts API); head `026479a835588a281517cf302e390e6770b725bc`, created 2026-12-21T18:23:09Z, job `ent-audit-nightly` success, step `Enterprise audit run (FREEZE real)` 18:24:34Z to 18:40:12Z; artifact `ent-audit-nightly-FREEZE`, digest `sha256:40cd8d6a45bea4d74c8fd2ec7576a674ffe1dfe3ab738da69e20ff0c8f1f9e40`. The artifact content was read by the independent row re-audit ([`RE_C_ROW_REAUDIT_VERDICT_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/RE_C_ROW_REAUDIT_VERDICT_M3.md) claim note 7): 91 checks, 91 passed, 0 failed, per-check outcomes identical to run 1. |
| Regression gate (push) | run 50853932454 | success; artifact `governance-fast-026479a835588a281517cf302e390e6770b725bc-50853932454-1` |
| ci full | run 50854742120 | success |
| boundary-gates | run 50853932421 | success |
| Local CHANGED-SINCE audit (AUD-09) | `AFS_W7_05_M3_evidence/audit_changed_since/` | exit 0, status PASS, mode CHANGED-SINCE, certifying_run True, 55 planned / 55 executed / 0 skipped, 0 failed checks, coverage label PARTIAL, baseline `38db01540ecb797108ae6d9a054f23205f96f675`, current SHA M3, duration 1456875 ms; report md sha256 `65c803d37c45dbbc5c7e53d107201d4e451c168a0c28bf60c05f886738d4abfc`, report json sha256 `981d36db1ecc47cd433edcc593c8a5d3f153b104395fb01f838a8d9724a6d81f`; findings: none |
| Local FAST audit (AUD-09) | `AFS_W7_05_M3_evidence/audit_fast/` | exit 0, status PASS, mode FAST, certifying_run True, 91 planned / 91 executed / 0 skipped, 0 failed checks, coverage label PARTIAL, baseline `38db01540ecb797108ae6d9a054f23205f96f675`, current SHA M3, duration 2482937 ms; findings: none. The console log states "FAST is not full enterprise certification"; the report limitations are the same two as for CHANGED-SINCE (FRZ-PRD live qualification dimension remains OPEN; ECAP-P2) plus "FAST mode skips internal_pending and non-executable partial entrypoints". Report md sha256 `55a3bc7e323e9d0afc8d0417ae67d25379bd401f9312e680a7f221b1f2ad2a41`, report json sha256 `2c1d35ebd503237df1d9919af825b8a94bd4398d078e4d34a9821059283bea47`, console log sha256 `71c60f27eb14c3a528cb46c27106b0754c5a4dfd7d1f3e25efb442ebcbe3a0ba` (copies, LF). |
| Dimension A (delegated nodes) | `AFS_W7_05_M3_evidence/dima_runs.txt`, sha256 `df71c4a997b53aa9efa85c9a9b986973efe01a0f98a3cb85171dbd14ed1f5bca` | 14 runs, all exit 0; delegated nodes 57, passed 57, not passed none; 11 modules. Per-run JUnit sha256 in `AFS_W7_05_M3_RUN_INDEX.md` section 5. |
| Local run index | `AFS_W7_05_M3_RUN_INDEX.md` | every local run at M3 with command shape, exit code, counts and JUnit sha256; red cases and skips stated there |
| AUD-10 live ruleset read | `AFS_W7_05_FRZ_AUD10_LIVE_RULESET_RECORD.md` | the FREEZE artifact lists FRZ-AUD-10 as not exercised (`stage_gate_only`); the record holds the live rulesets of 2026-12-21 with sha256 |
| W7-03 ECAP section 2.C | `AFS_W7_03_ECAP_2C_VERDICT_RECORD.md` (this directory) and `AFS_W7_03_evidence/ECAP_2C_INDEPENDENT_VERDICT.md` | recorded there at its own SHA; not carried to M3 by this record |

The FULL, FREEZE and CHANGED-SINCE runs are the evidence for the audit modes (AUD-09) and supply report, SHA-attribution, drift and exit-status material for AUD-01..AUD-08. The mapping to rows is offered as input; each row's judgement belongs to the independent audit.

## Environment note

The CHANGED-SINCE audit ran in the clean checkout of M3 described in `AFS_W7_05_M3_RUN_INDEX.md` section 1 (Windows 11, Python 3.12.11, uv 0.13.4, `uv.lock` sha256 `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`). The environment-bound red cases of the local runs are registered in `known_red_register.v1.json` and listed in the run index; they are outside the audit runs above.

## Carried as stated, not resolved here

- Coverage label of the local CHANGED-SINCE and FAST audits: PARTIAL; FAST is not full certification.
- ENT-AUDIT limitation: "Path B: FRZ-PRD live qualification dimension remains OPEN" (printed in the M3 reports).
- ECAP-P2: a historical gate PASS at a scoped SHA does not imply current-HEAD PASS.
- FRZ-AUD-10: the stage-gate-only listing in the FREEZE coverage file is unchanged by the live read.

None of these is changed or closed by this record.

## Superseded 2026-12-21: record issued for `aabbddf4`

The text below was the record at `aabbddf4e70cf9c4dc0e5526359434069af06b2d`. It is kept as history and does not describe M3. Its headings are demoted one level.


Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W7-05, scope "FRZ-11; AUD-01..AUD-10")

This record is evidence only. It states no verdict; an independent audit judges the rows.

### Pin (aabbddf4)

Qualification SHA: `aabbddf4e70cf9c4dc0e5526359434069af06b2d`. This record covers that SHA only. A pending G2 re-pin (OD-AF-36) will require re-running the audit at the new pin; nothing here carries over to it.

### Rows in scope

Checklist: `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`.

| Row | Checklist subject | Checklist status as recorded |
| --- | --- | --- |
| FRZ-FRZ-11 | ENT-AUDIT-X independently CLOSED | PASS - SCOPED |
| FRZ-AUD-01 | full-platform enterprise audit runner exists | PASS |
| FRZ-AUD-02 | audit checks are modular and contract-driven | PASS |
| FRZ-AUD-03 | audit coverage maps frozen enterprise invariants / FRZ families | PASS |
| FRZ-AUD-04 | machine-readable and human-readable reports generated | PASS |
| FRZ-AUD-05 | every report attributable to exact repository SHA | PASS |
| FRZ-AUD-06 | baseline-vs-current drift comparison exists | PASS |
| FRZ-AUD-07 | new/resolved/regressed/unchanged findings distinguished | PASS |
| FRZ-AUD-08 | deterministic machine-readable exit status | PASS |
| FRZ-AUD-09 | full/freeze/changed-since audit modes or equivalent exist | PASS |
| FRZ-AUD-10 | post-freeze scenario-wave audit policy enforceable (OD-ENT-02) | PASS - COMPENSATING (SCOPED) |

### Evidence at aabbddf4

| Evidence | Reference | Result |
| --- | --- | --- |
| Enterprise audit FULL run (GitHub Actions, ENT-AUDIT) | run 50621021407 | success |
| FREEZE runs | 50618070189 and 50621024600 | success |
| Full unit run | 50618067522 | success |
| boundary-gates | 50617292220 | green |
| Local CHANGED-SINCE audit | since `6059d634`, baseline reported `38db01540ecb797108ae6d9a054f23205f96f675` | exit 0, 0 failed checks, coverage label PARTIAL |
| W7-03 ECAP section 2.C | `AFS_W7_03_ECAP_2C_VERDICT_RECORD.md` (this directory) and `AFS_W7_03_evidence/ECAP_2C_INDEPENDENT_VERDICT.md` | recorded there at its own SHA; see that record |

The FULL, FREEZE and CHANGED-SINCE runs are the evidence for the audit modes (AUD-09) and supply report, SHA-attribution, drift and exit-status material for AUD-01..AUD-08. The mapping to rows is offered as input; each row's judgement belongs to the independent audit.

### Environment note on the local CHANGED-SINCE run

An earlier local CHANGED-SINCE attempt exited 1. The only cause was that the local venv lacked the extras the pipeline installs (`qdrant-client`; check ENT-A-PRD-01), class ENV. The rerun after `uv sync --frozen --extra dev-ci --extra dev-ci-rag` (the same extras as `.github/workflows/enterprise-audit.yml`) exited 0 with 0 failed checks.

### Carried as stated, not resolved here

- Coverage label of the local CHANGED-SINCE and FAST audits: PARTIAL; FAST is not full certification.
- ENT-AUDIT limitation: "Path B: FRZ-PRD live qualification dimension remains OPEN".
- ECAP-P2: a historical gate PASS at a scoped SHA does not imply current-HEAD PASS.

None of these is changed or closed by this record.
