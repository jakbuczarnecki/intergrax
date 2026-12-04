# PLAN T-IGX-115-B — K3-F: held-path freeze CI workflow

Status: **FINAL FOR APPROVAL** (batch B1 fix). Not approved. Phase: **pre-G2 in full** (`.github/` is held from G2).

## 1. Purpose

Step 4 of the `T-IGX-052-I` amendment draft A1.1, split out as K3-F: CI wiring of the single held-path guard. No guard logic. Supports FRZ-FRZ-10; claims no row.

## 2. Dependencies

`T-IGX-115-A` and `T-IGX-052-I` merged; serialized with other `.github/` writers (`T-IGX-053-H`, `T-IGX-053-I`, `T-IGX-052-B`). Must be on `development` before G2. A guard interface other than section 4 needs a new digest.

## 3. Frozen write set

```text
.github/workflows/held-path-freeze.yml
tests/unit/governance/test_k3_held_path_freeze_workflow.py
governance/tickets/T-IGX-115-B.md
```

The first two files are **new**.

## 4. Technical contract

- Workflow name and job id `held-path-freeze`; `pull_request` and `push` to `main` and `development`; no `paths` or `paths-ignore` filter; no job-level `if`; checkout with `fetch-depth: 0`; `permissions: contents: read`; action pins equal to those in `ticket-governance.yml`; `uv sync --extra dev-ci --frozen`.
- One guard step: `uv run --frozen python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD`. No `--rehearsal-record`, no `continue-on-error`, no skip variable.
- The guard is active from G2 through the record (`FREEZE_HOLD`, Q1 default); the workflow itself holds no activation state. Not an ENT manifest check (PD2-03). Making the check required is an Operator settings action outside this ticket.
- The contract test starts with `assert path.is_file()`, pins all points above and rejects seeded mutations (path filter, job `if`, removed step, `continue-on-error`, `--rehearsal-record`).

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. Red-first and verification: `uv run pytest tests/unit/governance/test_k3_held_path_freeze_workflow.py` (at the base it fails on `assert path.is_file()`).
2. `uv run python -m scripts.governance.igx_gov ticket`

## 6. Operator questions

Q1 guard active at G2 with record phase `FREEZE_HOLD` (shared with `T-IGX-052-I` Q1): recommended default yes. Q2 separate K3 tickets: recommended default yes. Q3 move the CI wiring from 052-I to this ticket: recommended default yes.

## 7. Review and out of scope

Independent V reviewer. Out of scope: guard, schema and record (`T-IGX-052-I`), held-path set (`T-IGX-115-A`), ruleset settings, FRZ promotion, product paths.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-B.md` and no AI-tool attribution.
