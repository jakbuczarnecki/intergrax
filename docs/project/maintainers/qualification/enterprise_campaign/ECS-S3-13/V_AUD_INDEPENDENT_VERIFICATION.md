# ECS-S3-13 V-AUD independent verification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-13; contract C-AUD; evidence V-AUD).

Verifier: independent session; did not produce the record and edited none of the producer files or the register.
Producer record verified: `2409bd441f293d7c7a40f5885a7aee43c1597e66` (PR 1478), files `derive_audit_refs.py`, `audit_refs.jsonl`, `EVIDENCE.md` in this directory. `origin/development` at verification time: same sha. Method: re-derived from `enterprise_debt_register/register.jsonl` and the cited audit files with an independent script (not the producer's output); read-only.

Verdict scale: CONFIRMED, CONFIRMED_SCOPED (true with a stated limit), REJECTED.

## Claims

| # | Claim | Verdict |
|---|---|---|
| 1 | 174 rows in scope (`needs_independent_audit=yes`) | CONFIRMED |
| 2 | 47 RESOLVED to existing, revision-bound audits | CONFIRMED_SCOPED |
| 3 | 127 FREEZE_BLOCKER naming an ARCH-FREEZE audit | CONFIRMED |
| 4 | 0 unresolved | CONFIRMED |
| 5 | Register-vs-spec deviation (47 EQO-bound, spec says all 174 freeze-bound) is correct | CONFIRMED_SCOPED |
| 6 | 482 `tbd` rows recorded as exact blocker owned by ECS-S3-14/S3-15 | CONFIRMED_SCOPED |
| 7 | Determinism (sha256 `0a02072bfdb27b0ecaf93e1fdce94c19cc95aa72e0f74403a681459cce63706d`) | CONFIRMED |
| 8 | EC PRODUCT COMPLETE never waits on a freeze audit | CONFIRMED |

## Evidence

1. Python over `register.jsonl`: 1073 rows; `needs_independent_audit` yes 174, no 417, tbd 482. Rows with a non-empty `independent_audit_ref`: 174, all `yes`; no `no`/`tbd` row carries one. CONFIRMED.
2. The same script parsed `existing=` from each yes row's `independent_audit_ref`: 47 name an existing file; all 47 files exist on disk and carry an `Evidence pin` / `Source SHA` line with exactly one 40-hex sha. 45 are `AUD_SESSION_E.md` at `28c27cb896d02e0185b9fa02047411fa152f6469` (wb01 3, wb02 6, wb03 3, wb04 7, wb05 5, wb07 3, wb09 2, wb10 3, wb11 10, wb12 3), 2 are `c/A3-004/C01_SESSION_E.md` and `c/A6-004/C02_SESSION_E.md` at `8bdb0038d7a8fe506b5490a0ec2acad227e6b938`. Both shas are commits and ancestors of the verified HEAD (`git cat-file -t`, `git merge-base --is-ancestor`). Scope limits: (a) the pin is the audited source revision (TRAIN_PIN / Source SHA), not the commit that contains the audit file (the files do not exist at the pinned sha, for example the WB11 file was added later by `34c5b3c68`); this satisfies "audit bound to an exact revision" in the sense of the revision audited, and the record states it as `<path> @ <sha>` without claiming the file lives at that sha. (b) These audits are historical FAIL 30 / BLOCKED 15 / SESSION_E_RECORDED 2 (register `historical_verdict`; producer counts, not re-tallied here) with `re_audit_on_freeze_sha=true`: resolved means bound, not passed; a freeze-SHA re-audit remains in ECS-S7-07. EVIDENCE.md section 3 says so.
3. The remaining 127 yes rows have `existing=tbd`, `campaign=ARCH-FREEZE`, `verdict=PENDING_FREEZE_AUDIT`, `re_audit_on_freeze_sha=true`; 11 distinct named audits (PT-Q02-W4 39, PT-Q12 21, W8-PROMOTE-ADM 16, PT-FC-REPLAY 12, PT-Q06 9, W7-IIAC-EVOL-ENT 8, PT-Q10 6, PT-Q08-Q09-Q11 4, PT-Q07 4, PT-S01-S06-CI 4, PT-VBN 4) = 127, equal to the producer's count. The blocker is exact because the freeze ladder rungs have no revision (producer records G2, R, FCS, M3 as NOT SET; ladder not re-read here). Settlement in ECS-S7-07 is stated in the spec (S7-07 scope, freeze-SHA re-audits of rows bound to an ARCH-FREEZE audit; coverage row for the 174 rows). CONFIRMED.
4. 47 + 127 = 174; the independent script found 0 rows that are neither (no missing file, no pin-less file, no non-ARCH-FREEZE `tbd`). CONFIRMED.
5. The ECS-S3-13 scope text says "at the spec baseline all bound to an ARCH-FREEZE freeze audit"; the register (the authoritative data, which the scope names as "the 174 rows carrying `independent_audit_ref`") binds 47 to Campaign B-1 / C EQO audits with existing files. The acceptance wording "every reference resolves to an audit bound to an exact revision, or (freeze-bound references) ..." covers both populations, so following the register is correct, not a defect; the spec baseline sentence is stale and should be corrected by the spec owner (not done here). Scoped: the 47 are not freeze audits and still require re-audit on the freeze sha.
6. 482 `tbd` rows: no decided audit need exists, so they are outside "decided yes". The spec places the decided-audit-need criterion at ECS-S3-15 (TRIAGED) and impact work at ECS-S3-14; ECS-S3-15 depends on S3-13 and S3-14. Scoped: S3-13 acceptance ("every row with audit need = yes") holds for the 174 decided rows; whether any of the 482 becomes `yes` is open and needs a follow-up resolution after S3-14/S3-15 decide it. The producer states this and takes no decision.
7. `python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-13/derive_audit_refs.py --output-dir .tmp/v/r` (exit 0) then `sha256sum` of its output and of the committed `audit_refs.jsonl`: both `0a02072bfdb27b0ecaf93e1fdce94c19cc95aa72e0f74403a681459cce63706d`. The producer commit touches only the 3 files (`git show --stat 2409bd441`); the register is untouched. CONFIRMED.
8. Spec scan (python over all `#### ECS-S0..S6` blocks): no S0-S6 item lists an ECS-S7 task in `Depends`, and the only block outside S3-13 that mentions ECS-S3-13 is ECS-S3-15 (depends on S3-13, not on S7-07). Freeze-bound references settle only in ECS-S7-07. The spec maps EC-01..EC-25 only to S0-S6. CONFIRMED.

## Overall verdict

CONFIRMED_SCOPED. The producer's counts, blocker structure and determinism hold. Limits to carry forward: resolved audits are historical non-pass verdicts needing re-audit on the freeze sha (ECS-S7-07); the pinned sha is the audited revision, not the file's commit; the 482 `tbd` rows depend on ECS-S3-14/S3-15; the spec scope sentence "all bound to ARCH-FREEZE" is stale versus the register. No Operator decision is required.
