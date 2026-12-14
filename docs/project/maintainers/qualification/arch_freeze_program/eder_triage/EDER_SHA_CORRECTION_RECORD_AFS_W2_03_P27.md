# EDER register: citation SHA correction for the 101 accepted rows (AFS-W2-03-P27)

Status: PREPARED; effective only by the Operator's own merge of PR #1997 (the register edit to rows in the state EXCEPTION_ACCEPTED is Operator tier). Nothing in this record accepts, closes or fixes anything.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W2-03. Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a.

## What is corrected

- The 101 rows accepted by the Operator's decision of 2026-12-14 (cards A, B, C, D, F2a, F2c, F3, X, D0750; PR #1987) cite the commit `ac2e9d148130d1129a61792fe2a944ecb607e743` in `acceptance_record`, `closed_at_sha` and `closure_evidence`, and 31 of them also in `source_evidence`.
- That commit is not an ancestor of `development` (PR #1987 was squash-merged as `0f87e79c0332c7134a6492b402ba0cbe6b279fa4`). A closing SHA that is not an ancestor of the freeze candidate meets the reopen condition of those rows.
- Correction: every occurrence of `ac2e9d148130d1129a61792fe2a944ecb607e743` in those four fields is replaced by `0f87e79c0332c7134a6492b402ba0cbe6b279fa4` (40 characters, as the register contract requires). No other field and no other row changes.

## Why the replacement is allowed

The only files the rows cite at the old commit are the nine records `EDER_SIGNATURE_RECORD_<A|B|C|D|F2A|F2C|F3|X|D0750>_AFS_W2_03_P18.md`. Their git blob ids are identical at the old commit and at `0f87e79c0` (verified one by one with `git rev-parse <commit>:<path>`):

| Record | Blob id (both commits) | Rows |
|---|---|---|
| A | 646fa651c84c2f706ec0f7e3befb7582521eb5d5 | 16 |
| B | aa35b5a82b80b8cfbe7f1a679d5e896476cbebbb | 5 |
| C | e859a174353abb5e1d9128d036884cd0eebc1b4d | 17 |
| D | 1fb2c7c05e61780e5d2cc22c08f965d23e79ca12 | 11 |
| F2A | bc1784b778ae7c4e18832fae484b2b919a053d5e | 12 |
| F2C | 5565028d7cea424c90affb5404398c2a65d0b063 | 8 |
| F3 | 7b5e8673a452921369466390a463ffd3cd2710d2 | 24 |
| X | 17cdf40a4534dfeebc79e0fed77e8c692f2dc207 | 7 |
| D0750 | d69e206c801393a4acd7edc8485249f26c9b0a12 | 1 |

So the cited texts are byte-identical at the new commit and the citation is true there.

## What is not changed

State, disposition, severity, FRZ impact, the independent-audit need, owner, closure and reopen conditions, the accepting authority and the review trigger of the 101 rows are unchanged. The edit list `EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl` (group `SHAFIX`) holds, per row, only the changed fields among the four named above, and the tool `apply_eder_operator_decisions_p27.py` refuses a row that differs from the one the edit was prepared against.

## Citations in this PR

This PR may be squashed again, so no row cites a commit of this PR's own branch. Texts that existed at `0f87e79c0` are cited at `0f87e79c0332c7134a6492b402ba0cbe6b279fa4`. Where a record is amended or added by this PR (F1, F1X, RATIFY, D0171 records; the new Q record), the citation names that commit for the path and the field text adds that the decision text was added by PR #1997.
