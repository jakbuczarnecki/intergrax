# ENT-AUDIT-X - AFS-W8-02 independent IIAC audit (post-freeze baseline cycle)

Item: AFS-W8-02 (post-freeze enterprise audit baseline at M3).
Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W8-02).
Role: `independent-quality-auditor` (separate session, audit only). Policy `IIAC-2026-11-05.1` (IN_FORCE per the
activation record, read only), profile `iiac-v1`, assurance `process_enforced`. Audit date (UTC): 2026-12-31.

| Session | Id |
| --- | --- |
| Auditor (this session) | `2f6424f9-054a-4bc0-8209-626b4bafa3d6` |
| Implementation (certifying wave and evidence publication) | `c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1` |
| Certifier | pending (separate session, not yet run) |

Scope of this cycle: audit the evidence of the one certifying wave at M3 published by PR #2439. It does not certify
ENT-AUDIT-X CLOSED, ARCH-FREEZE CLOSED, AFS-W8-02 met, an OD-ENT-01 signature or any FRZ-AUD promotion. Instructions
`IIAC_SESSION_D_ENT_INDEPENDENT_AUDITOR_INSTRUCTIONS.md` step 1 only. Precedent: `../w5_11_38db015/`.

## 0. Verdict

**PASS_SCOPED**

At `TEST_EXECUTION_SHA` `af686cd497310f2133eae49caac86428a2a77546` every published byte matches
`publication_index.v1.json`, the closed FULL bundle matches its `evidence_manifest.v1.json` (sha256 `f66a8dc6...a4d7ec`,
recomputed here) with no extra and no missing file, the wave report and the L3 report agree with each other and with
the run record (11/11 stages, FULL 91/91, no finding), the check manifest digest `81c2635e...` equals the one
recomputed by this session from the code, and nothing outside `docs/` differs between the TES and the publication.

The verdict is scoped, not full, because: this session ran no test and reproduced no result (F-W802-003); the closed
bundle is FULL mode and the FREEZE wording is met only by OD-AF-119 point 1 (F-W802-001); the candidate baseline is not
in git (F-W802-002); 60 FRZ criteria are not exercised by the bundle (F-W802-004); FRZ-AUD-10 was not re-verified
(F-W802-005); and independence rests on a transcribed decision while this session was started by the implementer
session (F-W802-006). The verdict attests integrity and consistency of the published evidence. It is not a
reproduction of the wave.

## 1. SHA lock

| Role | SHA |
| --- | --- |
| `test_execution_sha` / `audited_implementation_sha` (TES, M3) | `af686cd497310f2133eae49caac86428a2a77546` |
| `evidence_publication_sha` | `01b6ee2afcd041b950943c9cfc015b82d72c1028` (squash merge of PR #2439) |
| `audit_execution_sha` | `01b6ee2afcd041b950943c9cfc015b82d72c1028` (`origin/development` HEAD at audit time) |
| Baseline in force | `accepted_baseline_sha` `38db01540ecb797108ae6d9a054f23205f96f675` (pre-freeze, unchanged) |
| Candidate (off git) | `candidate_baseline_sha` = TES, `check_manifest_digest` `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`, `findings` `{}` |

Genealogy: the TES and `01b6ee2af` are ancestors of `origin/development` (`git merge-base --is-ancestor`, both exit 0).
`git diff --stat af686cd4 origin/development -- . ':!docs'`: empty. The same range changes 201 paths under `docs/`.
The range holds six dependency bumps and their revert (PR #2437); only the net delta is empty (F-W802-007). The code
this session read at `01b6ee2af` is therefore byte-identical to the TES.

## 2. Evidence integrity (step 1)

| Check | Result |
| --- | --- |
| sha256 of the 8 files on disk in the tree | 8/8 equal to the run record |
| sha256 of the 7 files listed in `publication_index.v1.json` | 7/7 match |
| Files on disk in the tree | 8 (7 indexed + the index), no extra file |
| `publication_index.v1.json` sha256 | `9de9a71f...dea92c`, equal to the record; `qualification_sha` TES |
| `evidence_manifest.v1.json` sha256 | `f66a8dc6aa625285b6117b23122c021b2bd9deedaa7fa724274309fc87a4d7ec`, equal to the record and to OD-AF-119 point 1 |
| `evidence_manifest.v1.json` content | `qualification_sha` = `audit_execution_sha` = TES, `certifying_run` true, `check_manifest_digest` `81c2635e...` |
| Bundle closure | 5/5 listed artifacts match by sha256; 6 files in `l3-cli-full`, none extra, none missing |
| `qual_wave_report.json` | PASS, profile `certifying`, `certifying` true, `clean_tree` true, `pinned_sha` = `qualification_sha` = TES |
| `qual_wave_report.json` stages | 11/11 exit 0, none skipped: l1 342, l2 42, semantic_acceptance 69, semantic_matrix 91, adv31 33, ten13 13, vbn9 9, d31 2, l3_cli_full exit 0, l3_validate FULL 91/91, first_freeze_candidate exit 0 |
| `enterprise_audit_report.json` | `audit_mode` FULL, `certifying_run` true, `current_sha` TES, PASS, exit 0, `findings` [], 91/91/0, 31 VBN domains |
| `enterprise_audit_outcomes.json` | 91 entries, 91 unique ids, all executed, exit 0, no finding, none skipped |
| `manifest_digest()` recomputed (this session) | `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab` - equals bundle, report, VBN file and candidate |
| Byte preservation | the 8 tree files carry `-text` in git (`git ls-files --eol`) |
| Off-git originals (read only) | the 7 run outputs equal the published files; candidate `00bd800d...b920ad` and FREEZE report `6b1d0477...04f9b1` equal the record |

The repository verifiers `verify_b5_publication_tree` and `verify_closed_evidence_bundle` were not called (not among the
allowed checks). The run record reports them clean; this audit confirms that by its own recomputation only as far as
the rows above go.

## 3. Re-run at the TES (step 2)

None. Pytest, a qualification wave and CI are excluded for this cycle by Operator constraint. No published count was
reproduced. See F-W802-003.

## 4. FRZ-AUD-01..10

No FRZ-AUD row verdict is issued. The bundle's own `frz_coverage.v1.json` states that the check mapped to the AUD
family asserts family attribution only and does not exercise FRZ-AUD-01, -02 and -04 to -10 (F-W802-004). FRZ-AUD-10
stays as W5-11 left it, PASS - COMPENSATING (SCOPED), carried and not re-verified; no LIVE claim (F-W802-005).

## 5. Findings

See `findings.json` (F-W802-001..008): four MEDIUM, two LOW, two INFO. None shows a defect in the published bytes.
None is registered as a new deferred finding; `ARCH_FREEZE_DEFERRED_FINDINGS.md` is not edited by this audit.

## 6. Scope limits

1. No test was run; results are accepted on integrity and consistency, not reproduced.
2. The closed bundle is FULL mode. The FREEZE stage passed 91/91 but has no manifest and is not in git. The AFS-W8-02
   wording "FREEZE evidence bundle" is met by OD-AF-119 point 1, not literally. This audit does not extend that decision.
3. The candidate baseline is outside git; its binding is the record's sha256 (verified on the off-git copy).
4. 60 FRZ criteria in six families are not exercised by the bundle (declared residual M25a-f, OD-AF-119 point 3).
5. FRZ-AUD-10 COMPENSATING (SCOPED) is carried, not re-verified.
6. Independence: OD-AF-119 point 2 is a transcription of the orchestrator's account; this session was launched and
   briefed by the implementer session. Assurance `process_enforced`; session ids are host session ids, not
   cryptographic identities.
7. The published L3 report carries "Path B: FRZ-PRD live qualification dimension remains OPEN" and ECAP-P2; both are
   carried unchanged.
8. The run record section "Publication base" and the declared residuals of OD-AF-118 point 5 and OD-AF-119 point 3
   were read, not audited.

## 7. Explicit non-actions

No baseline promotion, no ladder pin, no OD-ENT-01 or OD-AF-16b record or signature, no FRZ-AUD promotion, no CLOSED
headline, no statement that AFS-W8-02 is met, no edit under `intergrax/`, `agents/`, `applications/`, `tests/`,
`scripts/`, `.github/`, `operator_decisions/` or the delivery specification, no CI dispatch.
