# AHS-W1-04: historical finding position statement

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W1-04; contracts C-DOC, X-9; H10, H14).

This statement lists the open historical items that touch W1 as they stand. It is information for the deciding authority (feeds AHS-W1-05 and the N6 statement of AHS-W8-05). It settles none of them, requests no settlement and issues no qualification, certification or acceptance verdict.

- Historical FAIL records stay FAIL. Nothing is rewritten: no history, historical ticket, plan or report (including AHE-0006 and the T-IGX tickets) is updated.
- Settlement of F-AHE-05, F-AHE-08 and historical noncompliance cases is reserved to the authorized authority (RM section 14.2). It is not a precondition of W1 or W2, and this task does not request it.
- "Status" is the status in the cited record at the time of writing (origin/development `3de73c05c219321a922bbe2c814de91a2d12aa23`). It was not re-derived here.

Record paths (all relative to the repository root):

- W1Q = `docs/project/maintainers/qualification/ahe_w1/W1_W2B01_CURRENT_STATE.md` (qualification SHA `6bb1734606bce81918f8c74d7d81fedad4991e70`; section 3 status, section 5 decisions).
- W1P = `docs/project/maintainers/qualification/ahe_w1/W1_W2B01_DECISION_PACKAGE.md` (earlier package, SHA `5617c23b5`).
- W1G = `docs/project/maintainers/qualification/ahe_w1/W1_GAP_CLOSURE_EVIDENCE.md`.
- HIST = `docs/project/maintainers/plans/satellites/AHE_HISTORICAL_RECORDS.md`.

## 1. Findings and historical cases

| Item | Current status | Current record | Source |
|---|---|---|---|
| F-AHE-05 canonical delivery and acceptance reconciliation | Open: scoped exceptions only (W1-B01, combined candidate PR 815); other phases pending, W2-B01 included. Settlement reserved. | W1Q section 3 (row F-AHE-05); W1P (findings table) | HIST; W1Q |
| F-AHE-08 mixed product and documentation write set versus single-kind publisher | Open: paired-publication exception approved, W1-B01-D authorization recovered, formal reconciliation NOT_CLOSED. Settlement reserved. | W1Q section 3 (row F-AHE-08); W1P (findings table) | HIST; W1Q |
| Commit `96079e545` (full SHA `96079e5459e19fe7160735f1ceae82c579372bb3`), AUD-11 | Open: message carries a prohibited `Co-authored-by` AI-tool trailer; HISTORICAL_METADATA_NONCOMPLIANCE / DISPOSITION_PENDING; history is not rewritten. W1G records it as unchanged and adds no tool attribution. | W1Q section 3; W1P (findings table); W1G (AUD-11 row) | HIST (historical commit metadata); W1Q |
| PR #865 and PR #879 merged before the required replay, AUD-12 | Open: process noncompliance cannot be re-run; the FAIL stands. W1G records the merge order, CP01 and the red CI of AHE-0005 as unchanged. | W1Q section 3; W1P (findings table); W1G (AUD-12 row) | HIST; W1Q |

## 2. W1Q decision items

W1D-n is the W1Q section 5 item D-n (namespace defined in the specification, section on decision namespaces). Each is a historical proposal; no decision is requested here.

| Item | Subject | Current status | Current record |
|---|---|---|---|
| W1D-2 | W2-B01 acceptance (merged without accepted AHE-0004, REPORT, CP02 and entry conditions) | Unresolved. The AHE-0004 acceptance proposal is carried by `AHS_W1_04_AHE_0004_DECISION_PACKAGE.md`; the W2-B01 disposition itself is not decided here. | W1Q section 5 (D-2) and section 3 row "W2-B01 merged without accepted AHE-0004" |
| W1D-3 | F-AHE-05 / F-AHE-08: reconcile, except, or record as non-blocking | Unresolved; findings open (section 1). | W1Q section 5 (D-3) |
| W1D-4 | Commit `96079e545` (AUD-11): accept as historical noncompliance or reject | Unresolved; no rewrite. | W1Q section 5 (D-4) |
| W1D-5 | PR #865 / #879 merged before replay (AUD-12): disposition as recorded FAIL or keep as blocker | Unresolved; the FAIL stands. | W1Q section 5 (D-5) |
| W1D-8 | Lifecycle of T-IGX-122-A, T-IGX-132-A, T-IGX-135-A | Unresolved: 122-A and 135-A `plan_pending`, 132-A `in_progress` at the W1Q SHA; ticket housekeeping, historical tickets are not updated here. | W1Q section 5 (D-8) and section 3 |
| W1D-9 | AHE-0006 REPORT: accept the replay result as evidence base or order a fresh-session replay | Unresolved; AHE-0006 REPORT not published. | W1Q section 5 (D-9) and section 4 |

W1D-1 (W1 acceptance), W1D-6 and W1D-7 are outside this statement (carried by AHS-W1-03 and AHS-W1-06 and the W1-CERT stage).

## 3. Status of this statement

Listing is not disposition. The W1Q recommendations (D-3 scoped exception, D-4 accept as historical, D-5 disposition as recorded FAIL) are historical proposals and are not adopted here. Any settlement is made by the authorized authority in its own record.
