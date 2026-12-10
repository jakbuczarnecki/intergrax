# ECS-S0-02 Governance-fast failure classification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S0-02 (contracts C-RUN, Q5; evidence V-RUN).

## 1. Run

| Field | Value |
|---|---|
| Baseline pin (ECS-S0-01) | `a3ca484201a870039925a07d756c21c3fc34400a` |
| Revision executed | `a29a917f6f77e3c02090a482ebbffa93dfcfdb6d` (descendant of the pin on `development`; 17 commits later) |
| Delta pin to executed | only additive `docs/`, `scripts/qualification/enterprise_campaign/` and `tests/` files; no file under `intergrax/`, `agents/`, `applications/` or `governance/` changed |
| Command | `uv run python -m scripts.governance.igx_gov prepush --profile fast` |
| Profile | fast (job `push-fast`), no xdist, no enterprise/full |
| Result | `PASS push-fast exit=0 10.8s`; final line `[INFO] igx_gov prepush: OK` |

Checks run in `push-fast`, all PASS: environment conformance (CI profile), `uv lock --check`, ruff on changed paths (no Python files in scope, skipped by the tool), agents reflection smoke audit, agents tier-3 import audit. Policy registry validation: OK.

Process note: `igx_goal test-claim --epoch 1` was attempted and refused by the sub-agent PreToolUse hook (only `igx_gov` commands are permitted to a sub-agent), so no claim was recorded by this worker. The orchestrator must record the claim and result (`test-record`) if the goal requires it. The run was a single run in one shell.

## 2. Classification table

| Failing check | Class | Owner | Fixing task / KR |
|---|---|---|---|
| none | n/a | n/a | n/a |

Failing checks: 0. Unclassified failures: 0 (acceptance: 0 unclassified).

## 3. Known-red correlation (C14)

Register: `docs/project/maintainers/qualification/arch_freeze_program/known_red_register.v1.json` (28 rows, count agreed in ECS-S0-01). Its rows describe failures of other jobs, for example KR-01 (`pyarrow` missing at collection in job `gate-tests`, class PROVEN-ENV). No KR row was triggered by, or is needed to explain, any check of `push-fast`. No known-red entry is used here and none is read as a waiver: a green fast profile says nothing about the status of any KR row, which stays open under its own owner node.

## 4. Limits of this record

- It covers the fast profile only. Failures of `gate-tests`, enterprise or full profiles are out of scope and are not implied green.
- The executed revision is a descendant of the pin, not the pin itself; the delta contains no product, governance or policy file, so the fast result applies to the pin.
