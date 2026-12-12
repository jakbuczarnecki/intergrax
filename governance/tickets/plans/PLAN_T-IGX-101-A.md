# PLAN T-IGX-101-A - EVOL-X post-closure scope delta (A-11) and B4 test reconciliation

Base: `development` @ 0f842fab6. Branch: `evolx-frz-restore` (worktree `_wt/intergrax/evolx-frz-restore`).
Design: [`agent-env/plans/EVOLX_A11_POST_CLOSURE_REAUDIT.md`](../../../agent-env/plans/EVOLX_A11_POST_CLOSURE_REAUDIT.md)
(lane specification, the 13 negatives, risks). Where this plan and the design differ, this plan wins.

## Goal

`evol_x_closure_publication_preflight.py --gate formal-closure` passes on `development` again without
rebinding the closed EVOL-X certification chain, by moving the A-11 reference SHA only for paths that a new,
independent, certifier-accepted re-audit covers.

## Operator decisions

- OD-PCD-1 = lane (not full re-certification). Operator chat 2026-12-03: "Delta lane + ticket".
- OD-PCD-2 = one auditor session covers S1 (path delta) and S2 (lane code).
- OD-PCD-3 = a fresh publisher session (role `implementer`, not the lane implementer, not the auditor) commits the
  auditor and certifier bytes unchanged, with sha256 checks against the producer's file list.

## Frozen delta (step 1, enumerated at 0f842fab6)

`git diff --name-only 3c4a641b3e48 HEAD -- <audited_implementation_sha prefixes>`:

- `testing_support/change_safety/discovery/closed_world.py`
- `testing_support/change_safety/discovery/closed_world_gates.py`
- `tests/qualification/evol_x/data/exclusion_register_cw12_baseline.v1.json` (new file)

Commits: 8d8276c99, 1de7e69ea, e419b4d5b. `evol_x_p03_independent_replay/` is unchanged since bbf3e33bc.
If any of these paths changes on `development` before merge, restart from step 4 at the new SHA.

## Write set

- `scripts/qualification/evol_x_closure_publication_preflight.py` (lane only; no change to existing checks)
- `tests/unit/qualification/test_evol_x_closure_preflight_b4.py`
- `docs/project/maintainers/qualification/iiac_evidence/EVOL-X-PCD/**` (auditor and certifier bytes only)
- `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (FRZ-EVOL notes cells
  restored to the certified text, commit 324959625; already done)
- this ticket, this plan, the design file

Out of scope: product trees, `testing_support/`, `tests/qualification/evol_x/`, EVOL-X certification record, manifest,
ladder, P2 constant, `EVOL_X_AUDITED_SCOPE`, `SCOPE_RESTRICTIONS`, FRZ dispositions, GitHub settings.

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | orchestrator | Freeze the delta (done above). Restore FRZ-EVOL notes (done, 324959625). | git only |
| 2 | Implementer I (fresh) | B4 reconciliation: align assertions with the current gate text (A-18 wording, A-23 folded into A-19, B-12 whole verifier tree) and repair the `repo` fixture so every `test_w402_03_*` test reaches the check it names (today 6 fail earlier with "certification record absent at the publication SHA"). No assertion may be removed or relaxed; a changed expectation must cite the gate line it tracks. | one pytest on the B4 file |
| 3 | Implementer I | Lane per the design (register `iiac_evidence/EVOL-X-PCD/PCD_REGISTER.json`, exact-path entries, fail closed on invalid entries, shared helper refactor without behaviour change, lane inputs join A-21/B-12). Append 1 positive and the 13 negatives. Commit L. | `uv run ruff check` on the 2 py files; one pytest on the B4 file |
| 4 | Auditor A (fresh, `independent-quality-auditor`, read-only on code) | At L: S1 audit of the frozen delta since 3c4a641b (CW-12 accepted ids equal the ACCEPTED ids at 3c4a641b; changes only make the gate stricter; LIM-01..10 and FRZ-EVOL dispositions still hold, LIM-06 in particular). S2 adversarial audit of the lane. Writes `EVOL-X-PCD/PCD-01/` (audit_scope.json, dossier, findings.json, test_matrix.txt, manifest v1, handoff). | the one pytest command in design step 3; the full `tests/qualification/evol_x` run only under the design's inventory condition |
| 5 | Publisher P (fresh) | Commit the auditor bytes unchanged (`audit_publication_sha`). | sha256 list check |
| 6 | Certifier C (fresh, `certification-governance-agent`) | Validate, write `certifier_disposition`, `EVIDENCE_INDEX.json`, the `PCD_REGISTER.json` entry. P commits them (commit C). | `verify_iiac_policy_activation.py --require-in-force` |
| 7 | C at HEAD = C | Success gates below. On failure BLOCKED, no edits by C. | see below |
| 8 | orchestrator (Operator process authorization of 2026-12-03) | `igx_gov ticket` scoped check, draft PR, independent review, merge without squash or rebase. | - |

Every fresh session differs from I, A, P, C and from the sessions behind 8d8276c99, 1de7e69ea, e419b4d5b.

## Success gates

1. `uv run python scripts/qualification/evol_x_closure_publication_preflight.py --gate formal-closure --json`: no A-11,
   `gate_a_pass` and `gate_b_pass` true.
2. `uv run python scripts/governance/verify_iiac_policy_activation.py --require-in-force` exits 0.
3. `uv run pytest tests/unit/governance/test_evol_x_real_repo_fresh_clone.py -q --tb=short` passes.

## Stop conditions

- A verdict other than PASS/PASS_SCOPED, or S1 shows a certified limitation or FRZ claim no longer holds: ESCALATION
  (code fix ticket or full re-certification).
- The activation corpus rejects the v1 PCD manifest: ESCALATION (v2 manifest with countersignature).
- A lane bypass: implementer correction loop, then re-audit S2.
