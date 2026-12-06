# PLAN T-IGX-053-I — PT-S06: boundary gates in CI and as required checks

Status: **FINAL FOR APPROVAL** (batch S1.4a; replaces the scaffold). Not approved. Prep: `docs/project/maintainers/qualification/arch_freeze_program/continuation/w5/PT-S06_PREP.md`.

## 1. Purpose

WP-12 node PT-S06 (kind SET; AR-52; DP-10, DP-13..DP-22): the tier-boundary gates run on every pull request and become required checks on `development`. FRZ rows: FRZ-REG-01..08, FRZ-REG-10, FRZ-AUD-01..09.

## 2. State at `development` @ `993c071ae`

`unit-tests.yml` runs boundary scripts only in `gate-governance-tier` (`workflow_dispatch`, profile `full`); `check_intergrax_no_applications_imports.py` is not called there. Plain-Python runs at that commit:

| Script under `scripts/maintenance/` | Exit |
|---|---|
| `check_intergrax_no_applications_imports.py` | 0 |
| `check_agents_no_tier3_imports.py` | 0 |
| `check_agents_vendor_imports.py` | 0 |
| `check_agent_registry_bypass.py` | 0 |
| `check_integration_vendor_imports.py` | 1 (`redis` import in `intergrax/integrations/providers/key_value_cache/redis/bundle.py`) |

## 3. Phase split (App V6.3)

| Part | When | Content | Prerequisites |
|---|---|---|---|
| A (repository) | **before G2** | new workflow and contract test | `T-IGX-046-H` merged; `T-IGX-053-H` Part A merged (serialized `.github/` writers); `T-IGX-052-I` guard prep first (RW_PLAN section 17) |
| B (settings) | **after G2**, after PT-S04 | required check and evidence | PT-S04 live; PT-G01 gates green at FCS; AR-26 fixes landed (DP-10); separate Operator authorization (C9, AR-52) |

## 4. Frozen write set

Part A (both files are **new**):

```text
.github/workflows/boundary-gates.yml
tests/unit/governance/test_pt_s06_boundary_gates_workflow.py
```

Part B (repository record only; **new** file):

```text
docs/project/maintainers/qualification/arch_freeze_program/continuation/w5/PT-S06_EVIDENCE.md
```

Plus, in both parts, `governance/tickets/T-IGX-053-I.md`.

## 5. Technical contract

Part A, `boundary-gates.yml`:

- Workflow name and job id `boundary-gates`; triggers `pull_request` and `push` to `main` and `development`; no `paths`, `paths-ignore` filter; no job-level `if`; `permissions: contents: read`; action pins equal to those in `ticket-governance.yml`; `uv sync --extra dev-ci --frozen`.
- One step per script, `uv run --frozen python scripts/maintenance/<name>.py`, for exactly the four scripts with exit 0 in section 2. No `continue-on-error`, no skip variables.
- `check_integration_vendor_imports.py` is **not** wired while red: no allowlist and no waiver is added here. Its product fix needs a named owner; wiring it, or any further PT-G01 gate, needs a plan amendment (new digest) before G2.
- The workflow is not registered as an ENT manifest check (MEP-AF2, PD2-03).

The contract test starts every case with `assert path.is_file()` on the workflow, so the base fails on an assertion. It pins all points above and rejects seeded mutations (path filter, job `if`, removed step, `continue-on-error`).

Part B (human only): add `boundary-gates` as required check on `development`, no ruleset bypass; record ruleset export, a red trial and a green run in `PT-S06_EVIDENCE.md`. Rollback: remove the required-check entry; revert the workflow only before G2.

Edge to ENT: `T-IGX-052-A` (ENT baseline prefreeze, node ENT-BASELINE-PREFREEZE) follows PT-S06. This plan and ticket are the cross-link; no checkpoint or ledger file is edited.

## 6. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. Red-first and verification: `uv run pytest tests/unit/governance/test_pt_s06_boundary_gates_workflow.py` (at the base it fails on `assert path.is_file()`).
2. `uv run python scripts/maintenance/check_intergrax_no_applications_imports.py` (exit `0`)
3. `uv run python scripts/maintenance/check_agents_no_tier3_imports.py` (exit `0`)
4. `uv run python scripts/maintenance/check_agents_vendor_imports.py` (exit `0`)
5. `uv run python scripts/maintenance/check_agent_registry_bypass.py` (exit `0`)
6. `uv run python -m scripts.governance.igx_gov ticket`

## 7. Review

Part A: independent V reviewer. Part B: `PT-AUD-ENFA` (separate session).

## 8. Operator question

Who fixes the `redis` import that keeps `check_integration_vendor_imports.py` red? Recommended default: a separate product ticket (before G2); the gate is then wired by an amendment of this plan (new digest). Any other answer leaves the gate unwired.

## 9. Out of scope

Product fixes, gate script changes, `unit-tests.yml`, baseline promotion (`T-IGX-052-A`), M3 pin.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-053-I.md` and no AI-tool attribution.

## 9. Amendment A1 (under mandate M-002, 2026-12-06)

Answers section 8: the `redis` import is fixed in this ticket, not by a separate product ticket. `client.py` (a named provider vendor boundary module) exports `type RedisClient = redis.Redis`; `bundle.py` annotates with it and no longer imports `redis`. No allowlist or waiver. `check_integration_vendor_imports.py` is then wired as the fifth `boundary-gates` step; the contract test pins five gate commands and proves the vendor gate green on the clean tree and red on a seeded violation. Added write set: `intergrax/integrations/providers/key_value_cache/redis/bundle.py`, `intergrax/integrations/providers/key_value_cache/redis/client.py`. Test contract additions: the five scripts exit 0; `tests/unit/integrations/providers/key_value_cache/test_redis.py`.
