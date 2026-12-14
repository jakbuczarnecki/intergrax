# EDER signature record D0171: Branch protection: accept the compensating control OPEN-BP-01 (D-0171)

Status: PENDING OPERATOR SIGNATURE. NOT accepted: the Operator's chat decision of 2026-12-14 accepted only cards A, B, C, D, F2a, F2c, F3, X and D0750; this card was not named and is not applied. Nothing in this record is accepted, closed or fixed. It has no effect on the register until the Operator signs the line at the end of this record. Merging, reviewing or reading this record is not an acceptance. A refusal is recorded by leaving the line empty or writing REFUSED in it.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Required status checks and pull request review are not enforced on development (the ruleset has only deletion and non_fast_forward). The Operator accepts the compensating control OPEN-BP-01 (pre-push gates, documented CI jobs, OD-ENT-02 threat model) instead of live branch protection. The impact stays BLOCKS.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: compensating control OPEN-BP-01 in place of live branch protection; impact BLOCKS unchanged). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: OPEN-BP-01: pre-push hooks and igx_gov ticket, documented CI jobs on development, verify_od_ent_02_compensating_control.py, auditor session, manifest and role-separation validators (OD_ENT_02_THREAT_MODEL.md, status DRAFT; ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:30).
- Review trigger: Required status checks are enabled on development (the row then closes), the compensating control degrades, or a direct push to development bypasses the gates.
- If the Operator refuses: The row stays DECISION_PENDING with impact BLOCKS; D-0779 stays dependent on it.

## Rows (1)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0171"></a>`EDER-D-0171` | Branch protection (CI enforcement) | TRIAGED (DECISION_PENDING) -> EXCEPTION_ACCEPTED | packet P10 section 2, checked 2026-12-13: branch protection API for development returns 404; ruleset 'Protect development' (id 26771061) holds only deletion and non_fast_forward, no required status checks, no required pull request; compensating control OD_ENT_02_THREAT_MODEL.md (DRAFT) and ARCH_FREEZE_OPERATOR_DECISION_REGISTER... | BLOCKS / INFO | OPERATOR (CONFIRMED) |

## Operator signature

One line. The register edit for these rows is applied only from a signed copy of this line (`apply_eder_signed_records_p18.py`).

SIGNATURE: I accept the rows of this record as stated. Operator: ______________ | Date: ______________
