# EDER signature package (AFS-W2-03-P18)

Status (2026-12-14): nine cards ACCEPTED by the Operator's chat decision, four cards PENDING. The register edit for the nine accepted cards (101 rows) is applied in this change. The four pending cards (54 rows) are not accepted and not applied.
Update (AFS-W2-03-P27, PR #1997): the four pending cards were decided by the Operator in chat on 2026-12-14 (F1 and F1X as named residual risks, RATIFY by name, D-0171 for development only), with D-0740 left out of F1. They take effect only by the Operator's own merge of PR #1997, which also corrects the citation SHA of the 101 rows and records Q1-Q3 (D-0005, F-0067). The edits are in `EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl`, the tool is `apply_eder_operator_decisions_p27.py`. The lines below describe the state before that PR.


Decision, exact words: "Akceptuję rekomendowane karty EDER, kontynuuj autonomicznie scaliłem 1985" (English: "I accept the recommended EDER cards, continue autonomously, I merged 1985"). The recommended cards named to the Operator were A, B, C, D, F2a, F2c, F3, X and D-0750. It is recorded by the orchestrating session; it is a chat decision, not a handwritten signature. Not named, therefore pending: F1, F1X, RATIFY (D-0661..0671, D-0673..0677) and D-0171.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a, on request of the Operator (2026-12-14). Input: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md`. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

## Records (13 cards, 155 rows: 9 accepted with 101 rows, 4 pending with 54 rows)

| Record | Group | Rows | Kind of acceptance  | Status |
|---|---|---|---|---|
| `EDER_SIGNATURE_RECORD_A_AFS_W2_03_P18.md` | A: live production, provider and capacity qualification outside the freeze | 16 | accepted residual  | ACCEPTED 2026-12-14 (chat decision), applied |
| `EDER_SIGNATURE_RECORD_B_AFS_W2_03_P18.md` | B: open decisions and gaps stay pending | 5 | accepted residual  | ACCEPTED 2026-12-14 (chat decision), applied |
| `EDER_SIGNATURE_RECORD_C_AFS_W2_03_P18.md` | C: verified by-design limits | 17 | accepted residual  | ACCEPTED 2026-12-14 (chat decision), applied |
| `EDER_SIGNATURE_RECORD_D_AFS_W2_03_P18.md` | D: recorded stage decisions (without the 7 delegated rows) | 11 | accepted residual  | ACCEPTED 2026-12-14 (chat decision), applied |
| `EDER_SIGNATURE_RECORD_F2A_AFS_W2_03_P18.md` | F2a: decisions signed in tracked records | 12 | accepted residual  | ACCEPTED 2026-12-14 (chat decision), applied |
| `EDER_SIGNATURE_RECORD_F2C_AFS_W2_03_P18.md` | F2c: EBH-7 skips with an executed equivalent | 8 | accepted residual  | ACCEPTED 2026-12-14 (chat decision), applied |
| `EDER_SIGNATURE_RECORD_F3_AFS_W2_03_P18.md` | F3: scope limits of closed stages | 24 | accepted residual  | ACCEPTED 2026-12-14 (chat decision), applied |
| `EDER_SIGNATURE_RECORD_X_AFS_W2_03_P18.md` | D-0632, D-0729, D-0748, D-0749, D-0760, D-0778, D-0779 | 7 | accepted residual, named per row  | ACCEPTED 2026-12-14 (chat decision), applied |
| `EDER_SIGNATURE_RECORD_F1_AFS_W2_03_P18.md` | F1: closed, evidence partly missing | 18 | closed without checkable evidence only  | PENDING, not accepted, not applied |
| `EDER_SIGNATURE_RECORD_F1X_AFS_W2_03_P18.md` | F1-X: closed, no audit report on the tree | 19 | closed without checkable evidence only  | PENDING, not accepted, not applied |
| `EDER_SIGNATURE_RECORD_RATIFY_AFS_W2_03_P18.md` | D-0661..D-0671, D-0673..D-0677 | 16 | ratification by name of delegated decisions, then accepted residual  | PENDING, not accepted, not applied |
| `EDER_SIGNATURE_RECORD_D0171_AFS_W2_03_P18.md` | D-0171 | 1 | compensating control OPEN-BP-01 accepted; impact stays BLOCKS  | PENDING, not accepted, not applied |
| `EDER_SIGNATURE_RECORD_D0750_AFS_W2_03_P18.md` | D-0750 | 1 | 47 failures unrecoverable historical count  | ACCEPTED 2026-12-14 (chat decision), applied |

Each record lists every row id, its state now and after, the reason (the evidence of the P10 packet), the residual, the owner, the compensating control and the review trigger (no expiry date; the acceptance lasts until a trigger fires), what happens on refusal, and one empty signature line. A record may be signed or refused independently of the others.

Not in this package: F2b as a routine group, EDER-F-0169, group N, group K other than D-0171, all withheld rows, D-0659, D-0660, D-0759, D-0769 (reviewer closures), and every row of `EDER_SETTLEMENT_TABLE_AFS_W2_03_P23` (a plan, not an acceptance).

Rows taken out after re-verification against the current register: none. All 155 rows are TRIAGED, none is closed, none changed since the packet, and none is in the P23 table.

## The exact register edit (applied for the nine accepted cards)

`EDER_REGISTER_EDITS_AFS_W2_03_P18.jsonl` holds one object per row (all 155): `reg_id`, `group`, `card_status`, `record`, `base_sha256` (hash of the row before the edit) and `set` (the fields to write). The tool `apply_eder_signed_records_p18.py` applies a card only when its record carries the recorded decision line (or a later filled signature line); it refuses a pending, unknown or already applied card and any row that changed since the edit was prepared, and it writes the register byte-stable.

Applied to `register.jsonl` (101 rows, nothing else): `lifecycle_state` and `disposition` set to `EXCEPTION_ACCEPTED`, `closure_evidence`, `closed_at_sha`, `closed_by`, `reviewed_by`, `acceptance_record` (`<record>#<row anchor>@<sha of the commit that holds the decision>`), `accepting_authority`, `exception_scope_ref`, `review_by_or_reopen`. For 31 rows (F3 24, X 6, D-0750) whose only source evidence is untracked, `source_evidence` also gains the pointer `<record>@<sha>`, because the ECS-S3-14 check requires a tracked decision record that contains the row's origin id; the records of F3, X and D0750 got an identifier annex for that, and no term changed. Proven by diff against the register before the edit: no other row and no other field changed; severity, FRZ impact, `needs_independent_audit`, `closure_condition`, `next_track`, `next_track_basis`, `owner_ref` and `owner_status` are identical (rows owned by OPERATOR stay OPERATOR).

No pre-G2 row (D-0005, D-0364, D-0371, F-0067, F-0116) is in this package. Rows taken out: none. No field that only the Operator can fill is left empty in the accepted records.

## Effect on the register (measured)

| Counter | Before | Now (9 cards applied) | If the 4 pending cards are also accepted |
|---|---|---|---|
| lifecycle CLOSED (FIXED) | 78 | 78 | 78 |
| lifecycle EXCEPTION_ACCEPTED (ACCEPTED-RESIDUAL) | 0 | 101 | 155 |
| lifecycle TRIAGED | 493 | 392 | 338 |
| lifecycle INGESTED | 502 | 502 | 502 |
| DEFERRED | 25 | 9 | 9 |
| UNDISPOSED | 970 | 885 | 831 |
| partial | NOT_ESTABLISHED | NOT_ESTABLISHED | NOT_ESTABLISHED |

The W2-03 criterion (PARTIAL = 0, DEFERRED = 0, all N/A rows evidenced) is not met.

## Path tier and what the Operator must do

Operator tier: the Operator merges this PR. The register is an elevated path with the `debt` check, which accepts only agent-settable values; `EXCEPTION_ACCEPTED` and its acceptance fields are not among them, so the guard sends the register change to the Operator tier (exit 3, "OPERATOR MERGE READY"). The signed-authorization mechanism of the guard is inert (no `operator_authorization` block, no signers), so there is no authorization line to type. A sub-agent never merges.

To accept a pending card later: fill its signature line (name and date) in its record, commit, run `apply_eder_signed_records_p18.py --record-sha <that commit> --cards <card>` (first with `--dry-run`), commit `register.jsonl`, and merge.
