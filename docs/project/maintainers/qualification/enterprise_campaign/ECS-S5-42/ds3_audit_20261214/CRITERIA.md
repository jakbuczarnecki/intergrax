# DS-3 audit (EQOA-A7-030): criteria, written before any result

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (block ECS-S5-42, item ECS-S5-42-DS3).
This file was committed before `RESULTS.md` existed. It changes no status, register row or product code.

## Pinned object

`origin/development` = `2765679a5e4e388e7de27a083a99325bbfc08d89` (full SHA, tip when the audit started, 2026-12-14). All checks run from a worktree at this SHA (the audit branch adds only this directory).
Audited baseline of the original acceptance: `1548640708c850b3fbfca3f2db0e5ecfee4274dd`.

## Sources

- S1: `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`, decision `OD-ROUTE-DS3-2026-11-07` (re-audit covers at least C-1, C-2, the F8 inventory, and the classification of the 76a98cb3f citation (F-05); nothing in C-1, C-2, F-03, F-04 is waived; pytest one invocation at a time).
- S2: `iiac_evidence/TOOL-LIFE-X/audit/AUD-TOOLLIFE/AUDIT_REPORT.md` (conditions C-1, C-2; F-05; F8 inventory = 12 files of `TOOL_LIFE_X_R4_FINAL_ROOT_CAUSE_AND_PARENT_ACCEPTANCE_EVIDENCE.md` section 5, 67 tests).
- S3: `iiac_evidence/TOOL-LIFE-X/audit/AUD-TOOLLIFE2/AUDIT_REPORT.md` (earlier post-fix audit; open F-11/C0, condition C-4).
- S4: `ECS-S5-15/COR_DRV_CLS_RECORD.md` section 1.4 and `ECS-S5-42/CROSS_CUTTING_REGISTER.json` row `B:EQOA-A7-030`.
- S5: `ECS-S5-34/INDEPENDENT_REVIEW_TOOL_LIFE_X_V3.md` and `_RECHECK.md` (reference only, not relied on for any result).

## Criteria

| ID | Criterion | Source | Method |
| --- | --- | --- | --- |
| G1 | Pin: the SHA above resolves, is `origin/development`, and the baseline is its ancestor | S1 | `git cat-file`, `merge-base --is-ancestor` |
| G2 | C-1 landed: a commit that reconciles `tests/unit/runtime/tools/test_tools_side_effect_safety.py` is an ancestor of the pin and not of the baseline; the four formerly red tests keep their safety assertions (no skip, no xfail, no removed assert) | S1, S2 | `git log`, `git diff`, grep for skip/xfail |
| G3 | C-1 green: `test_tools_side_effect_safety.py` passes whole at the pin | S2 | one pytest run |
| G4 | C-2 landed: a commit making the F3 streamable-HTTP parent-cancel test event-driven is an ancestor of the pin and not of the baseline | S1, S2 | `git log`, `merge-base` |
| G5 | C-2 green: `test_mcp_catalog_f3_streamable_http_physical_l3.py` passes as a whole module (in module order) at the pin, `uv run --extra mcp` | S2 | one pytest run (the original failure was order dependent) |
| G6 | F8 inventory: the 12 named files exist at the pin and pass 67 of 67 | S1, S2 | one pytest run |
| G7 | F-05: `76a98cb3f` is the SKILL-X publication commit and `f5c933097` the TOOL-LIFE-X P0 record, so the citation is a documentation slip, not an evidence defect | S1 | `git show` |
| G8 | F-11/C0 (open at S3): a post-S3 change terminalises the external-operation record when `pool.submit` fails without a boundary, and its regression file passes at the pin | S3 | `git log`, one pytest run on `test_tool_life_x_c0_no_boundary_submit_failure_terminal.py` |
| G9 | Drift: `invoker.py` changes since the baseline are listed and classified as to whether they could affect G3, G6, G8 (covered by the executed tests, or not) | S1, S3 | `git log`, diff reading |
| G10 | Operator mode: decide whether G1-G9 needed an Operator-mode (heavy) run; name what stays unrun | S4 | reasoning from the run sizes |
| G11 | Open-PR sensitivity: state which conclusions ECS-S5-42-P39 (invoker.py) and ECS-S5-39-OPP (LKW operation profile) could change | brief | open-PR lookup, diff reading |

Verdict rule: PASS_SCOPED only if G1-G8 pass; any failed G2-G8 gives NOT ACCEPTED or CONDITIONAL with the defect named. F-03 and F-04 are not re-decided by a code audit and stay open whatever the verdict.
Memory: at most one small pytest at a time, each only with at least 3 GB free RAM.
