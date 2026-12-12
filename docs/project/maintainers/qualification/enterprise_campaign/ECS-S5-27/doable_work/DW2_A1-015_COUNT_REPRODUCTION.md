# DW2 A1-015: PROD-Q-P0 replay count 438 / 436 / 0 / 2

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-27-DW2.
Current revision: `6e0837090cf3301c1fb28e72c70fd3f24b846022`. Claim location: `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:551` and `:2183` (also `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:407`): "mandatory `tests/qualification/prod_q/` replay: 438 collected, 436 passed, 0 failed, 2 skipped, exit 0, 468.30s, log `.tmp/session/PROD-Q-P0-FINAL-B6-QUALIFICATION-REPLAY/run.log`" at execution SHA `8b3db6763e4b5ee1d6b3815c4b7f601152169afe`.

## What was checked

1. The log: `.tmp/session/PROD-Q-P0-FINAL-B6-QUALIFICATION-REPLAY/run.log` is not tracked and not in this tree (`git ls-files` finds no such path). The count cannot be re-read from it.
2. The test set at the execution SHA versus now (read from git objects, no checkout, no test run), `tests/qualification/prod_q/test_*.py`:

| Revision | Test files | Static `test_` functions | of which parametrized |
|---|---|---|---|
| `8b3db6763` (claim) | 37 | 427 | 4 |
| `6e0837090` (now) | 46 | 470 | 15 |

   Since the claim: 9 test files added (`test_afs_prd05_*` 2, `test_prod_q_ec05_*` 1, `test_prod_q_ec06_*` 3, `test_prod_q_ecs_s1_11_*` 1, `test_prod_q_p2_r2_*` 1, `test_prod_q_r1_strict_http_follow_on_refusal.py` 1) and about 20 existing files and 3 support modules modified (`git diff --name-status 8b3db67 HEAD -- tests/qualification/prod_q`).
3. Collection at the claim SHA would need a checkout of `8b3db6763` (a second worktree); that is outside this item's allowed scope, and a collection at today's tree measures a different test set.

## Result

- The 438 cannot be reproduced at the current tree. The directory now has 46 files and 470 static test functions; the AUD (`ECS-S5-25/V_AUD_INDEPENDENT_VERIFICATION.md`, row A1-015) found 468 collected at `ce8b857c1`. Static counting at the claim SHA (427 functions, plausibly 438 after parametrize expansion) is consistent in size with the claim but does not prove it.
- What is reproduced in-tree: the P0 gate files (8 files) 133 passed + 2 skipped and the two P2/P3 gate files 10 passed, at `ce8b857c1` (`ECS-S5-25/evidence/junit.xml`, `manifest.json`, AUD reproduction).

## Corrected wording (proposal, not applied)

Replace "mandatory `tests/qualification/prod_q/` replay: 438 collected, 436 passed, 0 failed, 2 skipped, exit 0, 468.30s" by:

> At execution SHA `8b3db6763` the operator-session replay of `tests/qualification/prod_q/` was recorded as 438 collected, 436 passed, 0 failed, 2 skipped (exit 0, 468.30s); the log is not in the repository. The tree-recorded replay is the P0 gate set at `ce8b857c1` (133 passed, 2 skipped) and the P2/P3 gate files (10 passed), ECS-S5-25 evidence.

The roadmap is an ARCH-FREEZE/PROD-Q-owned record and was not edited.

## What remains

- Edit of the roadmap wording (and the two quoting records): PROD-Q stage owner, with an independent check. A full collection of `tests/qualification/prod_q` at `8b3db6763` would settle whether 438 was exact; that run belongs to ECS-S6-01 (Operator-mode, separate worktree), command: `git worktree add <parent>/_wt/intergrax/prodq-8b3db67 8b3db6763e4b5ee1d6b3815c4b7f601152169afe` then `uv run pytest --collect-only -q tests/qualification/prod_q` in that worktree.
