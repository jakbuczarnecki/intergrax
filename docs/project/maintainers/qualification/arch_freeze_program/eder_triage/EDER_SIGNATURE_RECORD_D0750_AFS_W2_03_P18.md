# EDER signature record D0750: COMPAT-X R2-P0-R2: 47 historical failures unrecoverable (D-0750)

Status: ACCEPTED by the recorded chat decision of the Operator, 2026-12-14. Exact words: "Akceptuję rekomendowane karty EDER, kontynuuj autonomicznie scaliłem 1985" (English: "I accept the recommended EDER cards, continue autonomously, I merged 1985"). Card: D0750. This decision is recorded by the orchestrating session; it is a chat decision, not a handwritten signature. The terms below (rows, limits, owners, compensating controls, review triggers) are exactly those prepared before the decision; none was changed.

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

## Source identifiers of the rows

Identifiers only, added with the recorded decision so that the register's decision-record check (ECS-S3-14) can find the row's origin in this tracked record. No term above changed.

| Row | origin id | entry id |
|---|---|---|
| `EDER-D-0750` | G4-0405 | A2-LIM-0406 |

## Operator decision

The Operator's chat decision accepts this card as stated. The register edit is applied only from this line (`apply_eder_signed_records_p18.py`).

OPERATOR DECISION: card D0750 accepted as stated | Date: 2026-12-14 | Operator: the Operator's chat decision of 2026-12-14, recorded by the orchestrating session (not a handwritten signature)
