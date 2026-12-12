# ECS-S5-29: V-AUD independent verification of the EQOA-A6-004 disposition record

Verdict: **CONFIRMED_SCOPED**.

Verifier: the `igx-implementer` sub-agent that wrote this file (finding-level verifier). It did not produce the disposition record (PR #1454, branch `worktree-agent-a9e449b74072354e1` @ `8864189b0`). It changes no product code, promotes no FRZ row, takes no decision.
Revision verified: `development` @ `76e3177a9ade9a98e8e7932c4571bf6dac736091`. `2b9dd4c47` (the record's revision) is an ancestor of it. The files the claims rest on (`digests.py`, `ECS-S3-03/`, `ENTERPRISE_AUDIT_BASELINE.json`) last changed at `6b9b63b00` (ECS-S3-03) or earlier, so they are identical at both revisions.
The record was read with `git show origin/worktree-agent-a9e449b74072354e1:<path>` (not yet merged).

## Per-claim result

| Claim in record | Check | Result |
|---|---|---|
| Matrix row `EQOA-A6-004`: MEDIUM, EVIDENCE_DEFICIENCY, owner ENT-AUDIT-X, `PLANNED`, related `EDER-F-004`, revalidation required, closure criterion TRAIN_PIN or post-FCS | `enterprise_quality_oversight/eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl` row read | CONFIRMED. The row has `original_classification` EVIDENCE_DEFICIENCY, `current_status` PLANNED and the stated closure criterion. (The record gives the path without the `enterprise_quality_oversight/` segment; content matches.) |
| Register `EDER-F-0175` text (60 of 225 criteria, families AUD, CTL, DEBT, FRZ, HRN, TRC, 42 PASS) | `enterprise_debt_register/register.jsonl` line 175 | CONFIRMED (title quoted exactly; origin `EQOA-A6-004`). |
| 91 manifest checks, `default_fallback_check_ids` = `[]` | `ECS-S3-03/frz_coverage_digest_record.v1.json`; `digests.py` `frz_default_fallback_check_ids` returns checks with no explicit attribution row | CONFIRMED. The record JSON gives 91 and `[]`. `test_every_manifest_check_is_mapped_at_family_level` passes against the live manifest. |
| Strict mode and seeded negative tests | `frz_coverage_artifact(..., strict=True)` raises `ValueError` on a fallthrough check; `test_seeded_unmapped_check_fails_strict_artifact` and `test_seeded_unmapped_check_fails_certifying_mode` pass | CONFIRMED. |
| Digests `81c2635e...d7ab` (manifest) and `0a75fd4a...0b39` (FRZ coverage) equal regenerated | `test_recorded_digests_equal_regenerated` passes; values equal those in the record JSON | CONFIRMED. |
| D-5 mismatch: baseline pin `0fe966e4...1b8b` vs regenerated `81c2635e...d7ab`, `pin_matches_regenerated: false` | `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` `check_manifest_digest` = `0fe966e43a10a561c38222b6cff30269e906633e61862d76aa29c1775e691b8b`; record JSON `pin_matches_regenerated` false; `test_pin_state_is_recorded_and_held_on_d5` passes | CONFIRMED. |
| Non-claim: per-criterion FRZ view (EDER-F-0175 60/42) not recomputed and not asserted | The S3-03 map is family-level (`_family_criteria`; `StageGateOnlyFamily` declaration: criteria no ENT check exercises, "attribution only", "not a status claim"). Nothing in the record asserts criterion-level coverage. | CONFIRMED as a correct non-claim. Part (b) (42 PASS rows without a mapped check) stays open. |
| Disposition: part (a) evidence delivered, part (b) and pin re-promotion = EXACT BLOCKER D-5; finding stays PLANNED | Matrix row still `PLANNED`; the record changes no matrix or register row | CONFIRMED. |

## Scope of the verdict (why SCOPED)

- Confirmed only for part (a) at family level. The family-level map shows every manifest check has an attributed family. It does not show that the 60 criteria named in `EDER-F-0175` have a check behind them (the code states those families are evidenced by stage-gate records, not by the enterprise audit).
- The D-5 blocker statement concerns the pin and is correct. This verification does not assess whether re-promotion would resolve part (b).
- Closure of `EQOA-A6-004` (`CLOSED_WITH_EVIDENCE`) is not supported by this record, and the record does not claim it.

## Commands and exit codes

- `uv run python -m scripts.hooks.igx_goal test-claim enterprise-campaign --epoch 1`: `{"answer": "run"}`, exit 0.
- `uv run python -m pytest tests/qualification/enterprise_campaign/s3_03 -q --junitxml=.tmp/s5_29_junit.xml` (no xdist): 5 passed, exit 0. Recorded with `igx_goal test-record enterprise-campaign --epoch 1 --junit .tmp/s5_29_junit.xml` (`{"recorded": 11}`).
- A separate run with `-p no:cacheprovider` returned exit 4 (no tests collected, option interaction); it is not a result and the runs above replaced it.
