# ECS-S5-41 A2-025 merge identity: V-AUD report

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (item ECS-S5-41; classes C-AUD, V-AUD). Finding: `EQOA-A2-025`.

## Independence statement

The auditor (a sub-agent of the `enterprise-campaign` goal, orchestrator session `080f74d3`) did not produce the audited change. The change is the EQO-A Campaign A dossier merged as PR #589 on 2026-11-15, outside this campaign. The auditor made no edit to the audited revision. Independence here is of authorship and execution only; this is not an Operator acceptance of any other independence.

## Audited revision

| Item | Value |
|---|---|
| PR | #589, base `development`, state MERGED, merged 2026-11-15T19:22:47Z |
| PR head (implementation) | `961cdefe07bbda3ae6d752edcaa6d24cdd5c30b1` |
| Merge commit | `76516c4dd6efa0f3f9ba3326b038a8c7888d9d3b` |
| Audited baseline of the dossier | `258bbf6abb6fdbb92ef0185d058527fbb1e47f04` |
| Ancestor of current `development` (`a3ca48420`) | yes: head, merge commit and baseline all pass `merge-base --is-ancestor` |

## What the record claims and what is true

1. The roadmap (EC-25) and the trace row say `EQOA-A2-025` was "recorded MERGED without ticket, PR or merge SHA". The matrix row in `eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl` has `current_status: MERGED` and empty `ticket`, `pr`, `implementation_sha`, `merge_sha`.
2. At `961cdefe0` the row in `campaign_a/findings/FINDINGS.jsonl` is `status: MERGED`, `merged_into: EQOA-A2-002` (both BLOCKER, `arch_freeze_impact: BLOCKS`, owner decision, authority Operator). The file is unchanged between `961cdefe0` and current `development`.
3. `MERGED` is a finding-register status: a duplicate folded into another finding. The handoff (`campaign_a/handoff/EQOA_INDEPENDENT_AUDIT_HANDOFF.md` line 39) and the baseline report ("Merged duplicates: EQOA-A2-025 -> EQOA-A2-002") state this. It does not name a git merge of an ARCH-FREEZE change. No ARCH-FREEZE product change exists to locate: the finding text concerns missing independent exact-SHA evidence for ARCH-FREEZE entry stages (SKILL-X, TOOL-LIFE-X, DIST-SCALE-X).
4. The only git change that introduced the `MERGED` status is PR #589 (`git log -S"EQOA-A2-025"` on `FINDINGS.jsonl` returns `961cdefe0` only). It has 100 files, none outside `docs/`, so it matches its claim "documentation only; no product path touched".

## Verdict

PASS_SCOPED. The "merged" record is located at an exact revision (PR #589, head `961cdefe0`, merge `76516c4dd`, ancestor of `development`) and matches what it claims (a docs-only dossier). The roadmap and trace wording "merged without merge identity" misreads a duplicate-merge status as a git merge; the matrix's empty ticket, PR and SHA fields are correct for a duplicate and were never a missing git merge.

Scope limit: this verifies merge identity only. It does not verify the substance of the finding, and it does not re-audit the dossier content.

## A2-025 disposition

- Merge identity: VERIFIED (above).
- The finding follows `EQOA-A2-002`. `A2-002` stays open, BLOCKS ARCH-FREEZE, and needs an Operator decision (accepted independence) or independent exact-SHA re-audits of the post-corrective stage SHAs. That is an exact blocker owned by the Operator and is not changed by this record.
- Proposed edits for the owner of the trace and roadmap (not made here, outside the write set): change the trace row (line 309) to "duplicate of A2-002, PR #589 / `76516c4dd`; open via A2-002", and drop the roadmap EC-25 sentence "A2-025 is unverified". The matrix row may take `pr: 589`, `merge_sha: 76516c4dd...`.

## Commands (exit codes)

| Command | Exit | Result |
|---|---|---|
| `git log --oneline --all --grep=A2-025` | 0 | no commit message names it |
| `git log --oneline -S"EQOA-A2-025" -- <campaign_a FINDINGS.jsonl>` | 0 | `961cdefe0` only |
| `gh pr list --state merged --search 961cdefe0 --json ...` | 0 | PR #589 (head `961cdefe0`, merge `76516c4dd`); #629 is an unrelated hit |
| `gh pr view 589 --json state,baseRefName,mergedAt,files` | 0 | MERGED into `development`; 100 files, 0 outside `docs/` |
| `git merge-base --is-ancestor 258bbf6ab HEAD` | 0 | ancestor |
| `git merge-base --is-ancestor 961cdefe0 HEAD` | 0 | ancestor |
| `git merge-base --is-ancestor 76516c4dd HEAD` | 0 | ancestor |
| `git show 961cdefe0:<FINDINGS.jsonl>` then parse | 0 | A2-025: MERGED -> A2-002; A2-002: OPEN |
| `git diff --name-only 961cdefe0 HEAD -- <FINDINGS.jsonl>` | 0 | empty (unchanged) |

No tests were run (docs-only).
