# EBH-7 / AFS-W6-11 — independent B6 verdict record, M3 candidate `af686cd497` (AFS-W6-11-P402)

**Specification:** [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) (AFS-W6-11).
**Auditor:** an AI agent that did not prepare the candidate (preparation: AFS-W6-11-P400, PR 2391). The launching orchestrator reported that the Operator recognized AI-auditor independence for B6 at this SHA on 2026-12-29 and records it separately as OD-AF-106; that record was not present at the audited head and was not read by this auditor.
**Consent for the run:** [OD-AF-105](arch_freeze_program/operator_decisions/OD-AF-105-ONE-EBH7-L3-REPLAY-RUN-CONSENT-M3-2026-12-29.md) (one run of `unit-tests.yml`, profile `ebh7_p3_l3`, dispatched by the B6 auditor; red not tolerated).
**Date:** 2026-12-29.

## Verdict

| Item | Candidate | Result | Evidence and limits |
| --- | --- | --- | --- |
| AFS-W6-11 independent B6 audit (AFS-W6-11-P402) | `af686cd497310f2133eae49caac86428a2a77546`, judged at replay head `5f0d22e11123658c1ed5bfa8634005c03097227d` | **PASS** | Run `52577791260`: 769 tests, 760 passed, 9 skipped (all registered), 0 failed, 0 errors. Sections below. Not an M3 pin, not a global FRZ PASS. |

**M3 is not pinned by this record.** The pin is made by a delegate under OD-AF-51 who is separate from the auditor (specification section 1.8a rule 3); AFS-W6-12 and the ladder rows stay PENDING.

## Replay run

- Run `52577791260`, <https://github.com/jakbuczarnecki/intergrax/actions/runs/52577791260>, `workflow_dispatch`, ref `development`, head `5f0d22e11123658c1ed5bfa8634005c03097227d`, attempt 1, conclusion `success`. Dispatched once; no re-run.
- Dispatch: `gh workflow run unit-tests.yml --ref development -f profile=ebh7_p3_l3 -f ebh7_test_execution_sha=af686cd497310f2133eae49caac86428a2a77546 -f ebh7_evidence_publication_sha=af686cd497310f2133eae49caac86428a2a77546`.
- Job `ebh7-p03-l3-qualification`: success, every step success. Other jobs of the workflow: skipped (not selected by the profile).
- Artifact `ebh7-p03-l3-af686cd497310f2133eae49caac86428a2a77546`, digest `sha256:94b3b4e17c92500f49e19a54039d69efd650d01cc0189cec81e19aed7f5c7835`; `junit.xml` sha256 `e6b769e8c1872ff28a31087e7c3dc9a5213f43800ff992cc6ce03d60ef234810`.
- Read from the downloaded artifact: `meta.txt` `qualification_status=COMPLETED_PASS`, `pytest_exit_code=0`; the four `*.exit` files 0; `junit.xml` 769 test cases, 0 failures, 0 errors, 9 skipped; `junit_summary=PASS`; `f10_attestation=PASS nodes=71 problems=0`; `skip_disposition=PASS skipped=9 registered=9 problems=0`; manifest pins, immutable digests and executable tree identity PASS (14 changed paths from the candidate to the replay head, all allowlisted).
- The 9 skips: TEN-E2E-04, -07, -11, -14; XDM-010, -016, -017, -029 (`proof requires tmp_path`); `test_ebh7_w9_proof_staging_dir_exists` (gitignored local staging).

## Checks before dispatch (local, at `5f0d22e111`)

| Check | Result |
| --- | --- |
| G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` and R `24831cb8d05be44ae176e6b7445c55ebad2aa9da` are ancestors of the candidate; the candidate is an ancestor of `HEAD` | confirmed |
| `git diff --stat G2 af686cd4 -- . ':!docs'` (and G2 to R) | empty |
| `render_ebh7_f10_normative_matrix.py --check` | `IN SYNC`, exit 0 |
| `pytest tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py -k test_b6_f10` | 2 passed, 3 deselected, exit 0 |
| `executable_identity_violations(af686cd4, 5f0d22e1)` | empty |

## Acceptance (AFS-W6-11)

- **R17 and PT-V04** (OD-AF-104: F10 `--check` and the two `test_b6_f10_*` nodes): green locally, and both nodes passed in run `52577791260`.
- **Known-red register** (`arch_freeze_program/known_red_register.v1.json`, 57 rows): every row with disposition `FIX` carries status `FIXED` (38); no `EXPECTED-RED-UNTIL` row; the rows without a `FIXED` or `PROVEN-ENV` status are KR-12 (class `OUT`) and KR-47 to KR-51 (disposition `OUT`); 13 rows are `PROVEN-ENV`. No open `FIX` row.
- **Product tree equals G2:** confirmed outside `docs/`.
- **M3 pinned:** not met yet; see above.

## Debt register rows

- `EDER-D-0569`: closed `CLOSED_VERIFIED` on this re-execution and dispatch. The pin used is the one recorded by AFS-W6-11-P400 (`MANIFEST.json` `TEST_EXECUTION_SHA`); the M3 pin record does not exist yet. If M3 is pinned at another SHA, this closure does not carry over.
- `EDER-D-0170`: non-implementer confirmation recorded as `independent_audit_ref`; disposition unchanged. Checked: `OD_ENT_01.json` names accepted baseline `480550d80b2515fc8cbd2a0ba6f79d1ee1c44541` and delegation `DELEGATION_ENT_OD_ENT_01.md@59ff53f47dea06c6307f618a75cb666f90728ac9`; that file is unchanged since that commit, names a signing session different from the listed implementer sessions and carries the delegation signature line; the archived baseline JSON names the same SHA; the SHA is an ancestor of `development`. Not checked: the SHA-256 of the signed text, the session logs and the IIAC manifest digest. The baseline was later superseded (AFS-W5-11, `38db0154`).
- `EDER-D-0172`: non-implementer confirmation recorded as `independent_audit_ref`; disposition unchanged. Checked at `3726c1da3a37f3c457e93bf44f1513adaedbf57d`: the roadmap and the ENT terminal report carry `CLOSED — INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION)`, IIAC `PASS_SCOPED`, operator scoped acceptance per OD-ENT-08, with OPEN-BP-01, F-W3-001 and Path B listed as open; the label is confirmed as scoped, not as a full independent acceptance. The SHA is an ancestor of `development`.

## Limits

- One run of the EBH-7 Protocol 03 L3 profile only. No full CI, no re-run of the known-red set, no other profile; the known-red result is a reading of the register, which declares itself a register of what is red and not evidence that anything passes.
- The full CI run 52156543680 remains red at an earlier SHA (DF-253); this audit says nothing about later full CI.
- Deferred findings DF-251 to DF-264 were not re-audited beyond DF-251 and DF-252.
- The G2 pin, the FCS declaration and its disclosed limitations were not re-audited.
