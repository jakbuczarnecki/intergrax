# ECS-S5-35: finding EQOA-A0-007 (IIAC in force) disposition record (C-DSP, V-DSP)

Revision: `development` @ `a29a917f6f77e3c02090a482ebbffa93dfcfdb6d`. Specification: task ECS-S5-35 (gap class G-DEC; decision D-5; I-8).
EC never records IIAC entry into force; this record consumes the existing records. It is a producer record, not an audit, and takes no decision on IIAC status.

## 1. What A0-007 claims

- Matrix row (`eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`, line 22): `EQOA-A0-007`, HIGH, `CERTIFICATION_DRIFT`, owner `PDC-X / IIAC-GOV-1`, status `BLOCKED`.
- Register row `EDER-F-0007`: "IIAC policy activation is not IN_FORCE at BASELINE_SHA: 71 ACT-N11 product paths changed after the audited SHA". Disposition `REQUALIFY_PENDING`; plan node `PT-Q03`; closure condition: `verify_iiac_policy_activation --require-in-force` exits 0 at FCS and no product path changes between `audit_execution_sha` and HEAD until M3, plus a terminal verification report. The plan sets two rebinds: RB-1 and RB-2 (AFS-W4-02, "IIAC IN_FORCE bound to G2").

## 2. IN_FORCE record consumed

Record: `docs/project/maintainers/qualification/IIAC_POLICY_ACTIVATION_RECORD.json`: `status` `IN_FORCE`, `policy_version` `IIAC-2026-11-05.1`, `effective_from_sha` and `policy_activation_sha` `d0147aa6d77649442312a9b738efe510c5d007a4`, `audit_execution_sha` `9c14f51c6221b902773744ab09b11f50719d97f9`, `product_qualification_sha` `6d88e7e381a9254ba2290d228ff741745fff3fec`, operator decision `IIAC-OD-T-IGX-100-A-ACT-N11-SCOPE-2026-12-02` (`IIAC_OD_ACTIVATION_T-IGX-100-A_ACT-N11-SCOPE_2026-12-02.md`). Its notes state: "Sets no ARCH-FREEZE ladder rung (E-3)."

Command at the revision: `uv run python -m scripts.governance.verify_iiac_policy_activation --require-in-force`, exit code 0. Output: `IIAC policy activation: IN_FORCE @ IIAC-2026-11-05.1 from d0147aa6...`; `IIAC product qualification @ HEAD: IN_FORCE_PRODUCT_NOT_CERTIFIED (910 product paths since 6d88e7e3...)`.

## 3. Reading against the closure condition

- Met at this revision: the activation record is IN_FORCE and the validator exits 0 (the stated "not IN_FORCE" part of the finding no longer describes the record).
- Not met: the closure condition is stated at FCS and M3, and the plan's RB-2 (AFS-W4-02) binds IN_FORCE to G2. `ARCH_FREEZE_SHA_LADDER.md` (lines 26-29) records G2, R, FCS and M3 as `NOT SET`. The product qualification state is `IN_FORCE_PRODUCT_NOT_CERTIFIED` (910 product paths since the product qualification SHA). No RB-2 activation record bound to G2 exists.

## 4. Disposition (C-DSP)

| Item | Disposition | Evidence link |
|---|---|---|
| EQOA-A0-007: IIAC IN_FORCE record | Cited: `IIAC_POLICY_ACTIVATION_RECORD.json` `status: IN_FORCE`, validator exit 0 (producer view, awaits V-AUD) | sections 2, 3 |
| EQOA-A0-007: closure condition at FCS / bound to G2 | EXACT BLOCKER (not a disposition) | section 5 |

## 5. Exact blocker

- Missing input: the pending AFS-W4-02 RB-2 IIAC activation record bound to G2 (and the G2, R, FCS, M3 rungs it depends on), plus the decision D-5 pin re-promotion where it applies.
- Owner: IIAC owner and ARCH-FREEZE (AFS-W4-02); the activation line is Operator-reserved. Not EC.
- State: G2, R, FCS, M3 `NOT SET` in `ARCH_FREEZE_SHA_LADDER.md` at the revision; product qualification `IN_FORCE_PRODUCT_NOT_CERTIFIED`.
- Unblocks it: ARCH-FREEZE sets G2 and records RB-2 (AFS-W4-02); then the validator is rerun at FCS. This task does not change the matrix, the register or any IIAC record.

Counts: 1 finding, 1 cited record, 1 blocker, 0 unaccounted, 0 double.
