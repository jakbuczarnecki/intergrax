# EDER signature package (AFS-W2-03-P18)

Status: PENDING OPERATOR SIGNATURE. Nothing in this package is accepted, closed or fixed. The register is not changed by this package. Reading, reviewing or merging it is not an acceptance; only a filled signature line in a record is.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a, on request of the Operator (2026-12-14) for "concrete records requiring my formal signature or authorization" per EDER group. Input: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md`. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

## Records (13 signatures, 155 rows)

| Record | Group | Rows | Kind of acceptance |
|---|---|---|---|
| `EDER_SIGNATURE_RECORD_A_AFS_W2_03_P18.md` | A: live production, provider and capacity qualification outside the freeze | 16 | accepted residual |
| `EDER_SIGNATURE_RECORD_B_AFS_W2_03_P18.md` | B: open decisions and gaps stay pending | 5 | accepted residual |
| `EDER_SIGNATURE_RECORD_C_AFS_W2_03_P18.md` | C: verified by-design limits | 17 | accepted residual |
| `EDER_SIGNATURE_RECORD_D_AFS_W2_03_P18.md` | D: recorded stage decisions (without the 7 delegated rows) | 11 | accepted residual |
| `EDER_SIGNATURE_RECORD_F2A_AFS_W2_03_P18.md` | F2a: decisions signed in tracked records | 12 | accepted residual |
| `EDER_SIGNATURE_RECORD_F2C_AFS_W2_03_P18.md` | F2c: EBH-7 skips with an executed equivalent | 8 | accepted residual |
| `EDER_SIGNATURE_RECORD_F3_AFS_W2_03_P18.md` | F3: scope limits of closed stages | 24 | accepted residual |
| `EDER_SIGNATURE_RECORD_X_AFS_W2_03_P18.md` | D-0632, D-0729, D-0748, D-0749, D-0760, D-0778, D-0779 | 7 | accepted residual, named per row |
| `EDER_SIGNATURE_RECORD_F1_AFS_W2_03_P18.md` | F1: closed, evidence partly missing | 18 | closed without checkable evidence only |
| `EDER_SIGNATURE_RECORD_F1X_AFS_W2_03_P18.md` | F1-X: closed, no audit report on the tree | 19 | closed without checkable evidence only |
| `EDER_SIGNATURE_RECORD_RATIFY_AFS_W2_03_P18.md` | D-0661..D-0671, D-0673..D-0677 | 16 | ratification by name of delegated decisions, then accepted residual |
| `EDER_SIGNATURE_RECORD_D0171_AFS_W2_03_P18.md` | D-0171 | 1 | compensating control OPEN-BP-01 accepted; impact stays BLOCKS |
| `EDER_SIGNATURE_RECORD_D0750_AFS_W2_03_P18.md` | D-0750 | 1 | 47 failures unrecoverable historical count |

Each record lists every row id, its state now and after, the reason (the evidence of the P10 packet), the residual, the owner, the compensating control and the review trigger (no expiry date; the acceptance lasts until a trigger fires), what happens on refusal, and one empty signature line. A record may be signed or refused independently of the others.

Not in this package: F2b as a routine group, EDER-F-0169, group N, group K other than D-0171, all withheld rows, D-0659, D-0660, D-0759, D-0769 (reviewer closures), and every row of `EDER_SETTLEMENT_TABLE_AFS_W2_03_P23` (a plan, not an acceptance).

Rows taken out after re-verification against the current register: none. All 155 rows are TRIAGED, none is closed, none changed since the packet, and none is in the P23 table.

## The exact register edit

`EDER_REGISTER_EDITS_AFS_W2_03_P18.jsonl` holds one object per row: `reg_id`, `group`, `record`, `base_sha256` (hash of the row as it is now) and `set` (the fields to write). Per row it sets `lifecycle_state` and `disposition` to `EXCEPTION_ACCEPTED` (the only values `register_schema.json` allows for a side exit) and fills `closure_evidence`, `closed_at_sha`, `closed_by`, `reviewed_by`, `acceptance_record` (`<record>#<row anchor>@<sha>`, the form the register test requires), `accepting_authority`, `exception_scope_ref` and `review_by_or_reopen`. It does not touch `severity`, `frz_arch_freeze_impact`, `needs_independent_audit`, `closure_condition` or `reopen_condition`; nothing is lowered or rewritten. The signer's name and the commit SHA are placeholders (`{SIGNER}`, `{RECORD_SHA}`) that `apply_eder_signed_records_p18.py` fills from the signed line and the command line. No name, date or authorization is pre-filled anywhere.

The F1 and F1X rows read "Closure without checkable evidence; not fixed and not verified" in `closure_evidence`, so the register never records them as fixed. D-0171 keeps impact BLOCKS and audit need `yes`.

## Expected effect (simulated on the current register, 1073 rows)

| Counter | Now | If all 13 records are signed |
|---|---|---|
| FIXED (CLOSED) | 78 | 78 |
| ACCEPTED-RESIDUAL | 0 | 155 |
| DEFERRED | 25 | 9 (the 16 group A rows leave DEFERRED) |
| UNDISPOSED | 970 | 831 |
| partial | NOT_ESTABLISHED (375 assessed, 56 partial, 698 unassessed) | unchanged: none of the 155 rows is in the partial inventory |
| freeze_ready | false | false |

The W2-03 criterion (PARTIAL = 0, DEFERRED = 0, all N/A rows evidenced, before AFS-W6-11) is not met by this package, even if every record is signed: DEFERRED stays 9, PARTIAL stays NOT_ESTABLISHED and 831 rows stay undisposed. The package removes 155 rows from the open set; the rest is in `EDER_SETTLEMENT_TABLE_AFS_W2_03_P23`. Signing 1 row (D-0171) does not change the BLOCKS impact: the row stays a BLOCKS exception under a named compensating control.

## Path tier and what the Operator must do

This pull request (records, edit file, apply script, test; all under `docs/` and `tests/`) is an ordinary-tier change and does not touch the register. The follow-up that writes `EXCEPTION_ACCEPTED` into `register.jsonl` is different: the register is an elevated path with the `debt` check. That check accepts only agent-settable values, and `EXCEPTION_ACCEPTED` (and the fields `acceptance_record`, `accepting_authority`, `exception_scope_ref`, `review_by_or_reopen`) are not among them, so the guard classes the register change as not recognized as non-weakening and sends it to the Operator tier (exit 3, "OPERATOR MERGE READY"). The signed-authorization mechanism of the guard is inert (the policy has no `operator_authorization` block and no signers), so no authorization line exists to type; the Operator lands the register change by merging it personally. A sub-agent never merges.

Steps (all by the Operator, in a checkout of branch `af-w2-03-p18-sign` after this pull request's content is on it):

1. Fill the signature line (name and date) of every record to accept; leave the line empty or write REFUSED to refuse. Commit the signed records (message e.g. "EDER signature records signed by the Operator") and note that commit's full SHA.
2. From the repository root run `python docs/project/maintainers/qualification/arch_freeze_program/eder_triage/apply_eder_signed_records_p18.py --record-sha <that SHA> --dry-run`, then again without `--dry-run`. The tool applies only signed groups, refuses everything (writes nothing) if a row changed since this package was prepared, and exits 2 if nothing is signed.
3. Run the register tests (`tests/unit/qualification/test_ec_register_triage.py`, `tests/unit/governance/test_eder_freeze_counters.py`, `tests/unit/governance/test_check_enterprise_debt_register.py`), commit `register.jsonl`, run the pre-push check and push the branch.
4. Mark the pull request ready for review (it is a draft) and merge it yourself. The merge of the register change is the landing, the signature in step 1 is the acceptance.

If the Operator wants only some groups, sign only those records: the apply tool skips the others and the unsigned rows stay as they are.
