# T-IGX-065-A — PT-T01: Campaign B tracked negative tests NT-01..NT-16

## Owner

AF-CLOSE (D-2, 2026-11-26)

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 3fd70874f7390d173c09cf74a5f82c8020ea71cd9ff3991eb31f7f461f65b0c3

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-065-A, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T19:27:29+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377ed59bc31e909e74556509cd10c7c6556
Delegate session: local_2ab6fe88-c831-4fa5-a4fc-5fb2cd0d84b7

Superseded approval (historical; ticket `Plan digest:` line before this signature was `2d916c97680a7d1c86ba836fbdcea3cfe42bde11c4df838108fb2d5f39023279`): operator @ 2026-11-23T13:30:00+01:00

## Implementer session

Implementer session: local_3271e255-3e28-4a68-bff2-fc03f72acb0e

## Scope

PT-T01 on development: registry SSOT tests/unit/campaign_b/_pt_t01_matrix.py. Held-out NT-04b, NT-07, NT-15e.

## Plan digest

Plan digest: 7d65eaa21bc69e660aa0542008d909daa83511e43066fb538849b57882b97001

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-1 T-IGX-065-A. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `3fd70874f7390d173c09cf74a5f82c8020ea71cd9ff3991eb31f7f461f65b0c3`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Verification evidence (2026-12-09, base origin/development e535ecd15)

- One pytest call over `tests/unit/campaign_b` (registry, NT-02 posture contract, tracked negatives executor; batch with 078-D and 078-E): PASS, 154 passed in the whole batch, 0 failed. This supersedes the 2026-12-04 red NT-02 posture run noted in the plan.
- Residual: HELD_OUT NT-04b and NT-07 route to T-IGX-051-J; NT-15e routes to a PT-WF follow-on. They are not run by PT-T01 and stay open.
- Residual: ruff check of `tests/unit/campaign_b` and an independent review were not run/recorded here (no `Review:` line). Lifecycle state stays in_progress until those residuals close.

## Residual closure (2026-12-09, base 83fd942fc)

- `uv run ruff check tests/unit/campaign_b`: All checks passed (no findings, no edits needed). An independent review is still open (no `Review:` line here).
- HELD_OUT blocker, NT-04b (A4-026, "detector scope") and NT-07 (A2-049, "trace classifier"): the matrix rows in `tests/unit/campaign_b/_pt_t01_matrix.py` have empty pytest targets (no test exists to run or make pass), and the owner ticket T-IGX-051-J has no file under `governance/tickets/`. The fix is product detector/classifier code plus new tests, which needs that owner ticket opened first; no RED-first test can be written under 065-A without inventing the unscoped behaviour. Not agent-fixable under this ticket.
- HELD_OUT blocker, NT-15e (X-ESC-E5, "ERL tenant"): empty pytest targets; owner is the PT-WF follow-on, and tenant isolation implementation is owned by T-IGX-043-J (state in_progress). Not runnable here.
- Registry guard `held == {"NT-04b", "NT-07", "NT-15e"}` stays; the three rows remain open and are not run by PT-T01.

## Held-row disposition and deliberate-defect runs (AFS-W3-20 / AFS-W2-09, 2026-12-10)

- NT-04b and NT-07: the code under test is test support (`tests/qualification/tenant_x/_r1_silent_substitution.py`, `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py`), not product code, and lies outside the PT-T01 write set. RW-PLAN v21 item Q-T01-01 is Operator-only (fixer ticket or accepted residual); owner ticket T-IGX-051-J has no file. Left HELD_OUT for an Operator disposition; reasons in the matrix are now explicit. NT-07 re-check against the current classifier: A2-049 stays open. A real new file with a restart/resume marker under a covered prefix (directory or stem, e.g. `intergrax/runtime/execution/`, `intergrax/contracts/execution_continuation`) is still classified A_CANONICAL_RESUME, because `_INVENTORIED_RESTART_RESUME_PATHS` is built from discovery itself; the T-IGX-077-C skip covers only paths outside discovery. Held pending Q-T01-01 (Operator).
- NT-15e (G5-03..06): belongs to the conditional PT-WF part JG-5b (ERL tenant scope: provider_invocation, admission_boundary), recorded "5b held" in RW-PLAN v21 NT-ROW-149. Held: JG-5b stays conditional under Q-WF-15 (orchestrator decision, RW_PLAN_v21:1191); not decided.
- Note: this section supersedes the 2026-12-09 closure line on NT-04b/NT-07 ("fix is product detector/classifier code"): the fix is test support, not product code.
- NT-08 stays CONDITIONAL (PT-WD owns the test). The registry guard `held == {"NT-04b","NT-07","NT-15e"}` is unchanged.
- Deliberate-defect runs NT-PTT01-01..04 (plan section 5A), all four defects applied together on the tree of commit 6221b5fc2 (the defect edits were never committed), one pytest call over the registry and NT-02 contract files: 8 failed, 21 passed. Red nodes: row_count_is_canonical and identifier_set_matches_canonical_inventory (01); mapped_source_files_exist and active_tracked_source_file_exists[...] (02); a4_006_emitter_gate_listed (03); nt02_strict_host_flag_requires_host_materialization (04); disposition_counts and held_out_ids also red (side effect of 01). Defects reverted, tree clean; the NT-01 probe node in `test_pt_t01_tracked_negatives.py` was not run (heavy executor).

## Lifecycle state

in_progress

## PT-T01 reconciliation (@ development)

- Registry tests/unit/campaign_b: 23 PASS (incl. NT-02 contract note).
- Active matrix: 88 PASS.
- NT-02: tracked GREEN; alpha pp_gov v2 FAIL expected (bare agent vs host-injected posture).
- HELD_OUT: NT-04b, NT-07 -> T-IGX-051-J; NT-15e -> PT-WF follow-on.
- NT-08: PT-WD owns test_wd_changed_since_default_deny.py.
- NT-15: tenant store isolation tracked; implementation owner **T-IGX-043-J** (PT-WF); PT-T01 probe only.
## Independent review request (M-002, 2026-12-09)

Independent C4 review requested through `igx_gov review-run`; the tool records the `## Review` lines. Lifecycle stays `in_progress` while NT-04b, NT-07 and NT-15e remain held. No PASS is claimed by this note.

## Review

Review: PASS @ 8331c1df0bbb99cfa0dbd1b74d142d52fd479e2e
Reviewer session: cli_20fe23df-5c2d-425f-99ba-4d29d3bf2cb4
