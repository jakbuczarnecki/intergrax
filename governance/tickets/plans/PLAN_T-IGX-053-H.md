# PLAN T-IGX-053-H — PT-S05: ticket-governance required stage

Status: **FINAL FOR APPROVAL** (batch S1.4a; replaces the scaffold). Not approved.

## 1. Purpose

WP-12 node PT-S05 (kind SET; AR-49): Stage 4/5, `ticket-governance` becomes a required check on `development`; optional `pull_request` rule. FRZ rows: FRZ-AUD-01..09.

## 2. Phase split (App V6.3)

`.github/` is held from G2, while PT-S05 settings come after PT-S04 (after FCS). The ticket is therefore split.

| Part | When | Content | Prerequisites |
|---|---|---|---|
| A (repository) | **before G2** | workflow file made ready to be required; contract test | PT-E02 merged (present: `ticket-governance.yml`); `T-IGX-052-I` guard prep first (RW_PLAN section 17) |
| B (settings) | **after G2**, after PT-S04 | ruleset changes and their evidence | PT-S04 live; AR-31 shipped; DP-64 and trial N3 before any `pull_request` rule; separate Operator authorization per ruleset change (C9, AR-49) |

## 3. Frozen write set

Part A:

```text
.github/workflows/ticket-governance.yml
tests/unit/governance/test_pt_s05_ticket_governance_workflow.py
```

Part B (repository record only):

```text
docs/project/maintainers/qualification/arch_freeze_program/continuation/w5/PT-S05_EVIDENCE.md
```

Plus, in both parts, `governance/tickets/T-IGX-053-H.md`. The plan file changes only through a new digest.

## 4. Technical contract

Part A:

- `ticket-governance.yml`: header comment only. Replace the statement that the job is not a required check with wording that stays true after Part B (required status is a ruleset setting recorded outside the file). No change of workflow name, job id, triggers, permissions, steps or action pins.
- New contract test pins: workflow name and job id `ticket-governance`; trigger `pull_request` with no `paths`, `paths-ignore` or `branches` filter; no job-level `if`; `permissions: contents: read`; steps run `verify_ticket_approvals.py --since` and `verify_commit_ticket_refs.py --ci --mode range`. The same assertion helper is run on seeded mutations (added `paths` filter, added job `if`, removed gate step) and must reject each.

Part B (human only; no settings change by an agent):

- Add the check `ticket-governance` as required; no bypass actors; the `pull_request` rule only after trial N3.
- Mandatory ticket-less docs-only PR trial under `docs/project/maintainers/qualification/` must pass the required check (MEP-AF2 section on the post-M3 allowlist, PD3-05/PD4-02).
- Record before/after ruleset export, trial PR link and rollback step in `PT-S05_EVIDENCE.md`.
- Rollback: remove the required-check entry or rule (AR-46 form).

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. `uv run pytest tests/unit/governance/test_pt_s05_ticket_governance_workflow.py -p no:cacheprovider`
2. `uv run python -m scripts.governance.igx_gov ticket`

Part A pins behaviour that already exists, so no natural red at the base is claimed; the seeded mutations are the negative evidence. Part B evidence is the trial PR and the ruleset export.

## 6. Review

Part A: independent V reviewer. Part B: `PT-AUD-ENFA` (separate session).

## 7. Out of scope

Stages 1-3 (PT-S01..S04), PT-S06, any other workflow, product paths, `scripts/`, disabling rollback rulesets.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-053-H.md` and no AI-tool attribution.
