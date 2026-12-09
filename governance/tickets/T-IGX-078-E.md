# T-IGX-078-E - FRZ-PLG-08 fact check under DP-30 and DP-37

## Owner

AF-CLOSE, lane K1-D. Opened by GA.2R (T-IGX-078-B) as an ownership ticket.

## Scope

FRZ-PLG-08 is OPEN in the FRZ acceptance matrix and had no owning ticket with a current verdict path. The matrix records that the dossier label "N/A-with-evidence (Path B)" is invalid for this row (DP-37).

The ticket owns:

- the fact check of the FRZ-PLG-08 verdict against the decisions DP-30 and DP-37;
- the planned negative test NT-PLG-08-1 (`tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py`, present in the tree).

Relation to T-IGX-051-F: that ticket owns the NOT_COMPOSED reachability gate and its node NT-RW-GATES-NC-RAISE; this ticket reuses the gate and starts after it. The DP-30 exception texts stay with the nodes PT-D09 and PT-D10.

The candidate write set is listed under this ticket in `docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json`. It is indicative. This ticket grants no write authority: a plan with an explicit write set and its approval are required first.

## Plan digest

Plan digest: 41ad889e5cc37c19592ada459adfc842151ceec326b4fb18a44b81d3e143497c

Canonical plan: [governance/tickets/plans/PLAN_T-IGX-078-E.md](plans/PLAN_T-IGX-078-E.md) (approved: see the Approved section).

## Out of scope

Every product or test edit until a plan is approved. No FRZ status is changed by this ticket file.


## Approved

Approved: operator @ 2026-11-29

Approval source: OD-AF-W3-FINAL-01 (ChatGPT ARCH-FREEZE orchestration session, AF-W3-FINAL-IMPLEMENTATION-02).

Decision basis: plan digest `41ad889e5cc37c19592ada459adfc842151ceec326b4fb18a44b81d3e143497c` verified against canonical plan file.

## Verification evidence (2026-12-09, base origin/development e535ecd15)

- `tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py`: PASS (in the one batch pytest call, 154 passed, 0 failed).
- `uv run python scripts/gates/check_not_composed_reachability.py --probe`: exit 0, `OK: NOT_COMPOSED reachability refuses pass-through (RevisionTrustAdmissionNotComposedError)`.
- DP-30/DP-37 fact check: `DS4_DECISION_RECONCILIATION_RECORD.md` lists DP-37 as "PLG-08, DEBT-05/06 deferrals disposed" with "No Path B conflict"; `RW_PLAN.md` row FRZ-PLG-08 is DISPOSITION (DP-37), owner T-IGX-078-E, test NT-PLG-08-1 (K1-D, DP-30). The `ARCH_FREEZE_NODE_LEDGER.md` records 078-E LANDED (commit `4b14219e2`) covering the NOT_COMPOSED probe only.
- Residual: no FRZ-PLG-08 verdict is issued by this ticket; the row stays OPEN (UPGRADE stays in DP-30 exception scope). No independent review performed (no `Review:` line). Lifecycle state unchanged.

## Lifecycle state

plan_approved

## Independent review request (M-002, 2026-12-09)

Independent C4 review requested through `igx_gov review-run`; the tool records the `## Review` lines. No PASS is claimed by this note.

## Review

Review: PASS @ c71414cb1904923f824ae8a584feefa74343d8be
Reviewer session: cli_cbc3017a-35d3-41e5-a2b2-1106696e6842

Plan: governance/tickets/plans/PLAN_T-IGX-078-E.md
