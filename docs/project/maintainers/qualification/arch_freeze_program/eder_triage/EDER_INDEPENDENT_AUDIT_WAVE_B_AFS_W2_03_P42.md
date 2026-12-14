# EDER independent audit record: wave B, 19 rows (AFS-W2-03, record P42-D)

## Auditor and revision

- Auditor kind: independent read-only AI agent (sub-agent `a4b7c1d62176e8136`, "P37 independent audit wave B" in the source), no tests run, no git. It is not the author of the audited rows. Model identity and prompt are not recorded.
- Audited SHA as given in the source: `45b8f9699` (abbreviated).
- Source: scratch file `P37_AUDIT_B.md`. Abbreviations of the source: RM = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, CL = `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (alias resolved by this record; the source does not give the path), GAP = `docs/project/maintainers/qualification/ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md`, FRZM = `docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`.

## Counts

1 PASS, 14 PASS WITH LIMITS, **4 FAIL** (total 19).

## FAIL (4)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0011 | **FAIL** | GAP:25; RM:2013; CL:319; `docs/project/maintainers/qualification/iiac_evidence/EVOL-X/b6_acceptance/EVOL_X_IIAC_B6_ACCEPTANCE_RECORD.md` | GAP:25 says "B6 unsigned", RM:2013 lists it as residual; the FRZ-EVOL rows do not cite the signed B6 record; FRZ-AUD-06 at CL:319 cites no record. PENDING_FREEZE_AUDIT binding |
| D-0524 | **FAIL** | RM:2075, RM:470; `docs/project/maintainers/qualification/HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md:3,258-260,119,140` | HARNESS-W7 HOST-01: the roadmap claims acceptance, the record says READY FOR AUDIT; 7 failures unclassified (:119, :140). Needs an independent exact-SHA audit and classification |
| D-0528 | **FAIL** | RM:2076, RM:471; `docs/project/maintainers/qualification/HARNESS_W8_BG_01_CURRENT_HEAD_RECERTIFICATION.md:3,200-201`; `docs/project/maintainers/plans/BACKGROUND_TASKS.md:33`; `docs/project/architecture/BACKGROUND_TASKS.md:7` | HARNESS-W8 BG-01: plan says CLOSED, architecture and record differ (file names of the two BACKGROUND_TASKS files as resolved by this record). Needs an independent exact-SHA audit |
| D-0532 | **FAIL** | RM:396, RM:472, RM:2077; `docs/project/maintainers/plans/BACKGROUND_TASKS.md:34`; `docs/project/maintainers/qualification/HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:31`; `docs/project/maintainers/qualification/enterprise_campaign/ECS-S4-01/V_AUD_INDEPENDENT_AUDIT.md:5-6,126,16` | SCHED-01: RM:396 and the plan say CLOSED while RM:472, RM:2077 differ. An audit exists: ACCEPT 15/15 @e299006f2, one-shot resume on SQLite only; recurrence and PostgreSQL excluded (:16) |

## PASS (1)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| F-0021 | PASS | not recorded in the result | none recorded |

## PASS WITH LIMITS (14)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| F-0009 | PASS WITH LIMITS | RM:582 | RM:582 still asks independent exact-SHA evidence; 14400 s soak NOT PROVEN |
| F-0010 | PASS WITH LIMITS | RM:567; RM:612 | RM:567 mixes BLOCKED/OPEN/DEFERRED; RM:612 "Next mandatory stage: PROD-Q" |
| F-0030 | PASS WITH LIMITS | RM:2257; RM:583; RM:584 | RM:2257 title covers closed stages; omits SCENARIO-FACTORY-X (RM:583) and SEF-X (RM:584) |
| F-0032 | PASS WITH LIMITS | RM:2080; RM:2084; RM:394-398; GOV_X1 record :64-69,:79 (file not named in the source) | record READY FOR AUDIT; "independently accepted" only qualified by RM:394-398 |
| F-0044 | PASS WITH LIMITS | RM:2013; GAP:5,67-68 | residual BLOCKERs not refreshed: RM:2013 lists FIND-FORMAL-B6, FIND-ACCEPTED-BASELINE vs GAP |
| F-0047 | PASS WITH LIMITS | docs/project/maintainers/qualification/platform_domain_completeness/PDC_FINAL_ACCEPTANCE_REPORT.md:1,3,25,33; OD-PDC-X-CLOSE.md:3,48,17,27 | pending/unsigned; OD-PDC-X-CLOSE :3 vs :48; exit criteria not met literally (:17); one replay failed, not rerun (ladder :27) |
| F-0048 | PASS WITH LIMITS | RM:2249; SFX_INDEX.md:11 | old text; bound to PENDING_FREEZE_AUDIT |
| F-0057 | PASS WITH LIMITS | RM:2237; RM:571 | git confirmation missing; RM:2237 "independently accepted" vs RM:571 |
| F-0085 | PASS WITH LIMITS | FRZM:179 | "PLG" token |
| F-0089 | PASS WITH LIMITS | CL:127 | truncated SHAs, no link; EBH-6 auditor identity not evidenced |
| F-0095 | PASS WITH LIMITS | FRZM:70-81; CL:174; CL:176; CL:177 | wildcard; TENANT-X not closed |
| F-0100 | PASS WITH LIMITS | not recorded | GX2-18: no proof of Nexus privacy; consistency check not verified |
| F-0130 | PASS WITH LIMITS | plan :11-12; architecture :22 vs :28 (files not named in the source) | Proposed vs APPROVED |
| F-0174 | PASS WITH LIMITS | not recorded | one implementer run at 264a70fbc, logs not committed |

## Non-claims

- The four FAIL rows are not accepted and not closed; they stay open with the missing audit or classification named above.
- PASS (F-0021) is the auditor verdict on that row only; no register edit follows from this record. PASS WITH LIMITS closes nothing.
- No test was run and git was not used by the auditor.

## Citation check

Mechanical check at `45b8f9699` (audited SHA as given in the source): the path must exist and every cited line must be in range. Aliases RM, CR, CL, GAP, FRZM, ADD are resolved as stated in the record; a bare file name is resolved only when it is unique in the tree. Line numbers written without a path (":NN") and scratch-file names are not checked. 39 distinct path and line citations were checked.

No broken citation found.
