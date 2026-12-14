# EDER signature record D0750: COMPAT-X R2-P0-R2: 47 historical failures unrecoverable (D-0750)

Status: PENDING OPERATOR SIGNATURE. Nothing in this record is accepted, closed or fixed. It has no effect on the register until the Operator signs the line at the end of this record. Merging, reviewing or reading this record is not an acceptance. A refusal is recorded by leaving the line empty or writing REFUSED in it.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

A targeted run at R2-P0-R2 (47 failed, 1633 passed) was never dispositioned. The capture and the 47 test ids exist nowhere in the repository or its history, so the failures cannot be reconstructed. The Operator accepts the count as an unrecoverable historical count.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: historical count, not recoverable). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: None for the 47 failures themselves; the QUAL-X owner may still supply the capture. The current COMPAT-X tests are separate (see live defect D-0751, owner AFS-W2-08-P52).
- Review trigger: The capture or the node ids are found, or a failure of the same categories reappears in a current run.
- If the Operator refuses: The row stays CANNOT BE CHECKED and undisposed.

## Rows (1)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0750"></a>`EDER-D-0750` | 47 failed / 1633 passed targeted run at R2-P0-R2 never dispositioned | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:443 is the only record (5 failure categories, no node ids); the capture .tmp/session/compat-x-r2-p0-r2/pytest-targeted.log was never tracked; enterprise_campaign/ECS-S5-27/doable_work/DW2_A2-051_SELECTION_SEARCH.md documents that the selection and the 47 ids exist nowhere in t... | CONDITIONS / MEDIUM | COMPAT-X (CONFIRMED) |

## Operator signature

One line. The register edit for these rows is applied only from a signed copy of this line (`apply_eder_signed_records_p18.py`).

SIGNATURE: I accept the rows of this record as stated. Operator: ______________ | Date: ______________
