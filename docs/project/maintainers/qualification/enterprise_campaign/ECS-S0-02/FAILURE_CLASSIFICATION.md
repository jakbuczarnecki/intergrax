# ECS-S0-02 Governance-fast failure classification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S0-02 (contracts C-RUN, Q5; evidence V-RUN).

This record replaces an earlier version that ran `igx_gov prepush --profile fast` (CI job `push-fast`). That is not the governance-fast profile (see section 5).

## 1. Profile and runs

Profile: CI job `governance-fast` in `.github/workflows/unit-tests.yml` (workflow name "Regression gate") = `validate_policy_registry.py` + `pytest tests/unit/governance/`. Source: GitHub Actions, push on `development`; job ids and conclusions re-read with `gh api .../actions/runs/<run>/jobs`; full job logs with `gh run view --job <id> --log`. Logs are not committed; sha256 digests, sizes, step conclusions and exit codes are in `RUN_RECORD.md` (same directory).

| Revision | Run | Job | Conclusion | Counts |
|---|---|---|---|---|
| `a3ca484201a870039925a07d756c21c3fc34400a` (ECS-S0-01 baseline pin) | 48592004816 | 149314204359 | failure | 1 failed, 3859 passed, 2 skipped |
| `b5281543f91424b08461a969849252ba5c55d306` (first red run containing `555307a09`, ECS-S1-08 #1440) | 48599485271 | 149341403377 | failure | 3 failed, 3857 passed, 2 skipped |
| `5e37203996a6ecc206b91a44b565ea7d7ffcf53e` (latest completed `development` push run when written) | 48600369286 | 149344553687 | failure | 3 failed, 3857 passed, 2 skipped |

Exit codes (from the job logs, line `Process completed with exit code N`): `Governance unit suite (DCP)` exit 1 in all three runs; step `Validate policy registry (TECHNICAL)` concluded `success` in all three (no explicit exit-code line in the log; a success conclusion under `bash -e` means exit 0). Details: `RUN_RECORD.md`.

Later `development` heads: the push run for `e9b07c055` (run 48602493379, job 149352475678) was still in progress when written; runs for newer heads were PR runs, cancelled. No later completed result is claimed. Local post-fix state: sections 3 and 4.

## 2. Classification table

| # | Failing test | Seen at | Root-cause class | Owner | Fixing task / KR |
|---|---|---|---|---|---|
| 1 | `tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_preflight_in_a_fresh_autocrlf_true_clone_reports_only_certifier_blockers`: `A-11 stale audit: audited scope changed after audited_implementation_sha: testing_support/change_safety/discovery/closed_world.py` | baseline and both later runs | Product/process defect: audited EVOL-X scope changed after its independent audit and no delta re-audit covers the change. Not a test defect, not environment. Not EC-owned. | Program AFS (change `566764356`, AFS-W3G-09b, #1432, changed `closed_world.py` after the audited sha) and the EVOL-X post-closure delta line (T-IGX-101-A; register `docs/project/maintainers/qualification/iiac_evidence/EVOL-X-PCD/PCD_REGISTER.json`, PCD-01 maps `closed_world.py` to its delta covering the earlier change; no PCD entry covers the `566764356` change) | Owning program task: a new EVOL-X PCD delta re-audit entry for `closed_world.py` after `566764356` (independent audit, Operator-tier IIAC evidence). No ECS task fixes it; no KR row is used. Not fixed here. |
| 2 | `tests/unit/governance/test_pdc_x_inventory.py::test_committed_inventory_is_current_and_closed_world` | from `555307a09` on | Product defect introduced by this campaign: new suite directory `tests/qualification/enterprise_campaign` not in the committed PDC-X inventory (`UNMAPPED:...`). | Enterprise campaign (ECS-S1-08 created the directory) | Fixed by this task (ECS-S0-02), section 3 |
| 3 | `tests/unit/governance/test_pdc_x_inventory.py::test_every_item_has_exactly_one_known_category_and_status` (`UNMAPPED`, `qualification_suite`, `INDEX_ONLY`) | from `555307a09` on | same as 2 | same as 2 | same as 2 |

Failures at the latest completed run: 3; unclassified: 0. Rows 2 and 3 are one cause. The baseline `a3ca48420` had only row 1; rows 2 and 3 were added by the campaign afterwards.

## 3. Fix of rows 2 and 3 (red first)

- Red (a separate detached worktree at `development` `eb2326330`, before the change): `uv run pytest tests/unit/governance/test_pdc_x_inventory.py -q` gave `2 failed, 9 passed`, process exit code 1, the two tests above.
- Change: `enterprise_campaign` added to `QUALIFICATION_FOUNDATION` in `scripts/qualification/pdc_x_inventory.py` (data constant, no scanner logic change), then `uv run python scripts/qualification/pdc_x_inventory.py --write` regenerated `PDC_CLOSED_WORLD_INVENTORY.json` (one item added). Category `PLATFORM-FOUNDATION`, status `INDEX_ONLY`, as for the sibling program suites (`qual_x`, `pdc_x`, `evol_x`, `dist_scale_x`, ...): campaign evidence suites sit outside any PDC semantic domain. No test was changed or weakened.
- Green (after, at the fix commit): same file `11 passed`, exit code 0; `uv run python scripts/qualification/pdc_x_inventory.py --check`: `364 items, 0 UNMAPPED, anchors resolved`, exit code 0. Commands and exit codes: `RUN_RECORD.md`.

## 4. Local state of row 1

`pytest tests/unit/governance/test_evol_x_real_repo_fresh_clone.py` was run once in this worktree: 15 errors at fixture setup, not the CI assertion. Cause: `git checkout` in the fresh clone fails with `Filename too long` under this worktree's deep Windows path (`.../ent_audit_x/b6_independent_handoff/...`). That is a local environment limit; the run neither reproduces nor refutes row 1, and the CI results in section 1 are the evidence. After this fix CI is expected to show only row 1 until its owner acts; that is a prediction, not a result.

## 5. Non-equivalent note: push-fast

An earlier run of `igx_gov prepush --profile fast` (job `push-fast`) on `a29a917f6` passed (`PASS push-fast exit=0`). That profile runs environment conformance, `uv lock --check`, ruff, agents smoke and tier-3 import audits; it does not run `tests/unit/governance/`. It says nothing about governance-fast and is not used for any statement above.

## 6. Known-red (C14)

`known_red_register.v1.json` row KR-08 (`ACT-N11: governance-fast reds after a product-path change (15 nodes)`, owner node PT-Q03, AFS-W3-22) enumerates the row 1 node (`test_real_preflight_in_a_fresh_autocrlf_true_clone_reports_only_certifier_blockers`) among its 15 nodes. It does not explain row 1 and is not used as a waiver:

- KR-08's signature is `ACT-N11 product path changed after the audited SHA: ...` (W0 probe PR #609); row 1 fails with `A-11 stale audit: audited scope changed after audited_implementation_sha: ...closed_world.py`, a different check and a different audited scope.
- KR-08's condition is a red only on a PR that changes a product path; its own note reads `Not a baseline red. It is the expected-red set of a PR that edits a product path.` Row 1 is red on the baseline `a3ca48420` and on later `development` push runs with no such PR.
- KR-08 is train-only and FIX-OPEN under its own task; matching a node id is not matching a cause. Rows 2 and 3 are in no register row.

So the register is not read for any statement here; row 1 stays a red gate under its owning program until a delta re-audit clears it. No known-red entry is read as a waiver.
