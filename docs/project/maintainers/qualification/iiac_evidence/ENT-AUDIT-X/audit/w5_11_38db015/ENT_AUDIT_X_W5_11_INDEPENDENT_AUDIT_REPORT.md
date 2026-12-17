# ENT-AUDIT-X - AFS-W5-11 independent IIAC audit (pre-freeze baseline candidate)

Item: AFS-W5-11 (pre-freeze ENT baseline recorded with SHA and digest).
Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-11).
Role: `independent-quality-auditor` (new session, audit only). Policy `IIAC-2026-11-05.1` (IN_FORCE), profile `iiac-v1`,
assurance `process_enforced`. Audit date (UTC): 2026-12-17.

| Session | Id |
| --- | --- |
| Auditor (this session) | `9e846b32-4b3d-4aa9-acda-7a0252465afa` |
| Implementation (qualification wave and evidence publication) | `2507f248-c217-445f-bb9b-cff9fc52ab09` |
| Certifier | pending (separate session, not yet run) |

Scope of this cycle: certify the AFS-W5-11 pre-freeze baseline candidate for promotion. It does not certify ENT-AUDIT-X
CLOSED, ARCH-FREEZE CLOSED, an OD-ENT-08 headline or any FRZ-AUD promotion. Instructions
`IIAC_SESSION_D_ENT_INDEPENDENT_AUDITOR_INSTRUCTIONS.md` steps 1, 3 and 4 only.

## 0. Verdict

**PASS_SCOPED**

At `TEST_EXECUTION_SHA` `38db01540ecb797108ae6d9a054f23205f96f675` the strict B5 tree is intact and closed-world, every
published byte matches `publication_index.v1.json`, the candidate baseline digest `81c2635e...` equals the check manifest
digest recomputed by this session from the TES code, the TES has no product delta against G2, and the targeted ENT L1/L2
suites plus ADV-31 and D31 pass again at the TES in this session. The scope limits are: FRZ-AUD-10 is COMPENSATING
(SCOPED) per OD-ENT-02 (no LIVE claim), the L3 wave was not rerun (no integrity check failed), and the published L3 report
keeps its own Path B FRZ-PRD limitation.

## 1. SHA lock

| Role | SHA |
| --- | --- |
| `test_execution_sha` / `audited_implementation_sha` (TES) | `38db01540ecb797108ae6d9a054f23205f96f675` (merge of PR #2145) |
| `evidence_publication_sha` | `181bf5883cfb3e17bbc9062ee999c37645fec983` (merge of PR #2147) |
| `audit_execution_sha` | `181bf5883cfb3e17bbc9062ee999c37645fec983` (`origin/development` HEAD at audit time) |
| G2 product pin | `bcb445293091656b47c22d6589b23398c0c23666` |
| Candidate baseline | `candidate_baseline_sha` = TES, `check_manifest_digest` `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`, `findings` `{}` |

Genealogy: TES and `181bf5883` are ancestors of `origin/development` (`git merge-base --is-ancestor`, both exit 0).
`git diff --stat bcb44529 38db0154 -- intergrax agents applications`: empty. `git diff --stat 38db0154 181bf588 --
intergrax agents applications tests scripts pyproject.toml uv.lock`: empty (the publication adds docs and `.gitattributes`
only), so validator runs at `181bf5883` use code byte-identical to the TES.

## 2. Mode A - evidence integrity (step 1)

| Check | Result |
| --- | --- |
| `verify_b5_publication_tree(<tree>, expected_qualification_sha=TES)` strict, repo HEAD `181bf5883` | no errors |
| `verify_closed_evidence_bundle(<tree>/l3-cli-full)` | no errors |
| sha256 of the 7 files listed in `publication_index.v1.json` | 7/7 match |
| Files on disk in the tree | 8 (7 indexed + the index), no extra file |
| `publication_index.v1.json` sha256 | `1882bfe5...a3271`, equal to the record |
| `qualification_sha` in index and `qual_wave_report.json` | TES; `pinned_sha` TES; `certifying` true; `clean_tree` true; status PASS |
| `qual_wave_report.json` stages | 11/11 exit 0: l1 342, l2 42, semantic_acceptance 69, semantic_matrix 91, adv31 33, ten13 13, vbn9 9, d31 2, l3_cli_full exit 0, l3_validate FULL 91/91, first_freeze_candidate |
| `enterprise_audit_report.json` | `audit_mode` FULL, `certifying_run` true, `current_sha` TES, status PASS, exit 0, `findings` [], 91 checks planned, 31 VBN domains, `manifest_digest` `81c2635e...` |
| `evidence_manifest.v1.json` | `qualification_sha` = `audit_execution_sha` = TES, `certifying_run` true, `check_manifest_digest` `81c2635e...` |
| `manifest_digest()` recomputed from TES code (this session) | `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab` - equals the candidate |
| Candidate baseline copy sha256 | `cfb1ddf0...edeb87`, equal to the record |
| Byte preservation | the 8 tree files and the candidate copy carry `-text` in git (`git ls-files --eol`) |

## 3. Targeted re-run at the TES (step 2)

Run in this session's own worktree switched to the TES (clean tree, `uv sync --frozen --extra dev-ci --extra dev-ci-rag`,
Python 3.12.11, uv 0.13.4, no xdist, unique `--basetemp`). Commands are in `test_matrix.txt`.

| Suite | Published | This session |
| --- | --- | --- |
| L1 `-m ent_l1 tests/qualification/ent_audit_x/unit` | 342 passed | 342 passed (exit 0) |
| L2 `-m ent_l2 tests/qualification/ent_audit_x/integration` | 42 passed | 42 passed, 109 deselected (exit 0) |
| ADV-31 (`_ADV_PATHS`) | 33 passed | 33 passed (exit 0) |
| D31 (`test_vbn_domain_validator.py`) | 2 passed | 2 passed (exit 0) |

The semantic, TEN, VBN and L3 CLI stages (about 2 h) were not rerun: no integrity check failed (brief, step 2).

## 4. FRZ-AUD-01..10 (step 3; auditor verdicts, no promotion)

| ID | Auditor verdict at TES | Basis |
| --- | --- | --- |
| FRZ-AUD-01 .. FRZ-AUD-09 | PASS | certifying FULL 91/91 at TES, `findings` [], strict B5 integrity, digest recomputed, L1/L2/ADV/D31 replay |
| FRZ-AUD-10 | PASS - COMPENSATING (SCOPED) | OD-ENT-02 compensating package; `verify_od_ent_02_compensating_control.py` at TES: PASS (package draft). No LIVE branch-protection claim (DF-028 still holds). |

Promotion of these rows is the certifier's and Operator's step, not this audit's.

## 5. Findings

See `findings.json` (F-W511-001..005). One new defect is registered as DF-033 in `ARCH_FREEZE_DEFERRED_FINDINGS.md`
(F-W511-002, LOW). No finding blocks the AFS-W5-11 promotion path.

## 6. Scope limits

1. FRZ-AUD-10 COMPENSATING (SCOPED) per OD-ENT-02; no LIVE claim.
2. L3 wave stages not rerun; L3 evidence accepted on strict integrity plus digest recomputation.
3. The published L3 report carries "Path B: FRZ-PRD live qualification dimension remains OPEN" and ECAP-P2; both are
   carried unchanged.
4. The candidate baseline JSON lies outside the strict tree; its binding is the record's sha256 (verified) and its digest
   (recomputed). Promotion needs it byte-identical in the baseline directory or a rerun at the TES.
5. Assurance `process_enforced`; the session ids are host session ids, not cryptographic identities.

## 7. Explicit non-actions

No baseline promotion, no ladder pin, no `B6_ACCEPTANCE_PUBLICATION_SHA` value, no OD-ENT-01 record or signature, no
FRZ-AUD promotion, no CLOSED headline, no edit under `intergrax/`, `agents/`, `applications/`, `governance/tickets/` or
`operator_decisions/`.
