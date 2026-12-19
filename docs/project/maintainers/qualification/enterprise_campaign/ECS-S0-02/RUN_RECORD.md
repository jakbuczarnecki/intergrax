# ECS-S0-02 run record (V-RUN: commands, exit codes, digests)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S0-02. Companion to `FAILURE_CLASSIFICATION.md`.

## 1. CI governance-fast runs (GitHub Actions, workflow "Regression gate")

Logs read with `gh run view --job <id> --log`; kept outside Git (about 230 KB each). sha256 is over the saved log file.

| Run | Job | Revision | Job | `Validate policy registry (TECHNICAL)` | `Governance unit suite (DCP)` | Result line | Log size (bytes) | Log sha256 |
|---|---|---|---|---|---|---|---|---|
| 48592004816 | 149314204359 | `a3ca484201a8` | failure | success | failure, `Process completed with exit code 1.` | `1 failed, 3859 passed, 2 skipped in 279.42s` | 227619 | `5bd43f456f233af43aaa95c596b9a62fdf3cb244b893783930a8e6cd51416dfe` |
| 48599485271 | 149341403377 | `b5281543f914` | failure | success | failure, `Process completed with exit code 1.` | `3 failed, 3857 passed, 2 skipped in 273.95s` | 234285 | `fe3e68fb93c789883d43e28b018e70277b841652ecabf612c52d7dcdf0beb323` |
| 48600369286 | 149344553687 | `5e37203996a6` | failure | success | failure, `Process completed with exit code 1.` | `3 failed, 3857 passed, 2 skipped in 324.93s` | 234951 | `cfbb60784921f923eaaa5a904b21f883d6ab19dc8108ed8ae3848f431fdc6b40` |

The validate step has no explicit exit-code line in the log; its conclusion `success` (shell `bash -e`) means exit 0.

## 2. Local runs (Windows, `uv run`)

| Step | Command | Tree | Result | Exit code |
|---|---|---|---|---|
| Red | `uv run pytest tests/unit/governance/test_pdc_x_inventory.py -q` | detached worktree at `development` `eb2326330` (parent of the fix) | `2 failed, 9 passed in 10.03s` (`test_committed_inventory_is_current_and_closed_world`, `test_every_item_has_exactly_one_known_category_and_status`) | 1 |
| Green | same command | branch at `8a455e5f5` (the fix) | `11 passed in 9.68s` | 0 |
| Inventory check | `uv run python scripts/qualification/pdc_x_inventory.py --check` | branch at `8a455e5f5` | `[OK] pdc_x_inventory: 364 items, 0 UNMAPPED, anchors resolved` | 0 |

The red run was re-executed on 2026-12-10 for this record at the parent revision; it reproduces the original red, it is not the original session's output (that log was not retained).

## 3. Not obtained

- The fresh-clone test file (`test_evol_x_real_repo_fresh_clone.py`) local run had 15 fixture errors from the Windows path limit; its exit code was not recorded and no claim rests on it (see `FAILURE_CLASSIFICATION.md` section 4).
