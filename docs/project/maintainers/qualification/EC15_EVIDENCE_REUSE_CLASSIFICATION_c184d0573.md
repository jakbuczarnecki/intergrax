# EC-15 / R15 evidence reuse classification receipt

Target revision: `c184d05732d6589e0f288dc03526d855ff3d0159` (`development`, clean tree).
Classifier: `scripts/qualification/ec_evidence_reuse.py classify` (`classify_all`, no re-execution results supplied).
Machine-readable rows: [`EC15_EVIDENCE_REUSE_CLASSIFICATION_c184d0573.json`](EC15_EVIDENCE_REUSE_CLASSIFICATION_c184d0573.json).

## Result (25 evidence items)

| Disposition | Count | Items |
| --- | --- | --- |
| `REUSED` | 0 | none |
| `INVALIDATED` | 20 | WB01-WB12 (recorded `28c27cb896`, 2060 input paths changed); W2-02, W2-06, W2-08..W2-13 (recorded `784eaef8d8`, 1017 input paths changed) |
| `REEXECUTED` | 0 | none at this revision |
| `REVALIDATION_REQUIRED` | 5 | W2-01, W2-03, W2-04, W2-05, W2-07 (recorded `deeb11cc89` is not an ancestor of the target, so inputs cannot be compared) |

## Review for wrongly `REUSED`

No item is `REUSED`. Every recorded revision predates the merged changes to product code, tests and scripts
(#1288, #1303, #1305, #1312, #1314, #1316), so each item with a comparable revision is correctly `INVALIDATED`; the
five with a non-ancestor revision fall to doubt. No item was misclassified; the classifier had two defects that could
produce a wrong result on other inputs (a dirty working tree reading as `REUSED`; a result without an integer exit
code), fixed in the elevated package `T-IGX-968-A` (PR #1317, not merged by the implementer).

The earlier re-execution record `runs/ec15/results.json` is for revision `c9ebf113fd`, not this revision, so it is not
carried over (R15: invalidated evidence is rerun).

## Exact blockers

All 25 items must be re-executed (becoming `REEXECUTED`) on the final revision. That revision does not exist yet,
because the following are not accepted and may still change inputs of the probes:

- EC-08 (compatibility and replay: current result unknown, partial)
- EC-09 (W4 finding settlement: 57-item owner subset partial)
- EC-12 (FRZ coverage data: audit verdict not verified)
- EC-14 (evidence debt: owner, audit and exception dispositions open)
- EC-19 (strict GCA integrity and ownership: not verified on a qualified revision)

Also open: `T-IGX-968-A` must be merged by the Operator before the corrected classifier is the one of record. Until the
final revision is fixed, EC-15 stays "not established"; this receipt classifies the current revision only.
