# ECS-S5-39 - disposition record for EDER-N-0001 and EDER-N-0002

Revision (read): `3390aebb1917a398698d3002069b49908b3f6a36` (`development`). Contract C-DSP, verification V-DSP.
Register: `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl` (rows 1070 and 1071). This record does not edit the register or any row status; the closure rule says mechanical derivation never closes a row and confirming owners, exceptions and BLOCKS changes are Operator decisions (`ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`, section "Evidence-debt rows (C05)").

Result: both rows are recorded with an exact blocker. Neither is a disposition under the spec definition (1.8: an exact blocker is not a disposition), so the ECS-S5-39 acceptance is NOT met by this record. Each row waits for a reserved Operator decision; no disposition was invented.

## Table (V-DSP)

| Row | Register state at the revision | Disposition type | Evidence link |
|---|---|---|---|
| EDER-N-0001 | `register_class` DECISION_PENDING; `disposition` DECISION_PENDING; `next_track` DECISION; `lifecycle_state` INGESTED; owner ARCH-FREEZE (CONFIRMED via `OP-EC-01/OD-EQO-09=A`); severity MEDIUM (OWNER_RATED); `frz_arch_freeze_impact` UNKNOWN; `triage_blockers` IMPACT_UNKNOWN, AUDIT_NEED_UNDECIDED | Exact blocker (no disposition) | below |
| EDER-N-0002 | `register_class` DEBT; `disposition` DECISION_PENDING; `next_track` DECISION; `lifecycle_state` INGESTED; owner DUP-X (CONFIRMED); severity UNRATED; `frz_arch_freeze_impact` UNKNOWN; `triage_blockers` SEVERITY_UNRATED, IMPACT_UNKNOWN, AUDIT_NEED_UNDECIDED | Exact blocker (no disposition) | below |

Counts: 2 rows in scope, 2 recorded, 0 dispositioned, 2 exact blockers, 0 missing, 0 double.

## EDER-N-0001 (Q-WA-03)

- Claim: the retrieval source scope (S2b) was relocated to `intergrax/contracts/rag_retrieval_source_scope.py` by T-IGX-043-G without deciding who may bind it.
- Closure condition (register): "Binding authority named and enforced at the composition root, or the relocation recorded as a scoped limitation."
- Evidence checked: the file `intergrax/contracts/rag_retrieval_source_scope.py` exists at the revision above (`ls`). The register's own narrative says it was cited at `6b94d202fb79a0611404f8d83d14505c6d7cb0c5` and was then only on `arch-freeze/rw-train`; it is now on `development`. Source excerpt, tracked: `enterprise_campaign/ECS-S3-10/sources/FOLLOW_UPS.L11-L18.txt` (digest in `ECS-S3-10/sources/MANIFEST.json`; token check in `ECS-S3-10/reconciliation_result.json`, `post_ingest_excerpt_checks.EDER-N-0001`: 0 missing). Mapping: `arch_freeze_program/continuation/EDER_DECISION_MAP.json` lists the row with no mapped DP and no mapped OD (`mapped_dp: []`, `mapped_od: []`).
- Search for a settling decision: none found under `enterprise_campaign/` or `arch_freeze_program/` (grep of the row id, run at this revision).
- Why no disposition: both closure options need a decision that only the Operator makes (naming a binding authority, or accepting a scoped limitation). Existence of the file does not name or enforce a binding authority.
- Exact blocker: missing input = Operator decision naming the binding authority for the retrieval source scope, or an Operator-accepted scoped limitation (D-2); owner = Operator, with ARCH-FREEZE as vocabulary owner; revision = `3390aebb1917a398698d3002069b49908b3f6a36`; unblocked by = a decision record under C-DEC (options, chosen option, consequence, binding revision), then ECS-S3-14 (impact) and ECS-S3-12 (audit need) are able to set impact and audit need. After that the row may be dispositioned as a settling owner decision or an Operator-accepted limitation.

## EDER-N-0002 (Q-WA-07)

- Claim: duplicate orchestration enums exist in Tier-1 runtime and Tier-3 application wiring; T-IGX-043-G leaves them in place (DUP-X item).
- Closure condition (register): "One canonical definition with the other tier importing it through a neutral contract, or an explicit statement that the mirror is intended."
- Evidence checked: the register row carries no SHA-pinned tracked path (`current_head_status` UNKNOWN), so the enums are named by no path and were never identified (the register narrative says they were not re-verified). Source excerpt: `ECS-S3-10/sources/FOLLOW_UPS.L11-L18.txt` (`post_ingest_excerpt_checks.EDER-N-0002`: 0 missing). Mapping: `EDER_DECISION_MAP.json` lists the row with no mapped DP or OD.
- Search for a settling decision or an implemented canonical definition: none found. No code change was made here (write set is docs only; a product fix is outside this task).
- Why no disposition: neither closure option is evidenced; picking "mirror intended" or "consolidate" is an owner/Operator decision, and severity is still UNRATED.
- Exact blocker: missing input = (a) identification of the duplicate enums (paths) and a severity rating, (b) an owner decision between one canonical definition and an explicit "mirror intended" statement; owner = DUP-X (confirmed owner) for (a), Operator for the reserved decision (b); revision = `3390aebb1917a398698d3002069b49908b3f6a36`; unblocked by = a path-level inventory plus the decision record, or a delivered neutral-contract change with targeted regression and independent verification.

## Commands (reproduce)

```text
git rev-parse HEAD                      # 3390aebb1917a398698d3002069b49908b3f6a36
python -c "<read register.jsonl, print rows where reg_id in (EDER-N-0001, EDER-N-0002)>"   # fields quoted above
ls intergrax/contracts/rag_retrieval_source_scope.py                                  # exists
grep -rlE "EDER-N-000[12]" docs/project/maintainers/qualification/enterprise_campaign docs/project/maintainers/qualification/arch_freeze_program   # no settling decision
```

## Limits

Not independent: this record is a read and states no verdict on correctness. Register status is unchanged. ECS-S3-11..ECS-S3-15 (classification, owner, impact, closure) were not merged at the revision above; ECS-S3-15 owns the register-wide disposition and may take this record as input.
