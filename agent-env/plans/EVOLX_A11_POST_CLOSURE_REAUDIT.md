# EVOLX_A11_POST_CLOSURE_REAUDIT - clear EVOL-X preflight A-11 after post-closure scope changes

Status: DESIGN (binding execution plan: governance/tickets/plans/PLAN_T-IGX-101-A.md)
Base: `development` @ 0f842fab6. Author role: architect (no edits outside this file).

## Problem

`scripts/qualification/evol_x_closure_publication_preflight.py` `_gate_a_shas` (lines 1647-1654) diffs every
`EVOL_X_AUDITED_SCOPE` prefix (line 214) from the manifest `audited_implementation_sha`
(`3c4a641b3e48...`) to HEAD and reports A-11 for the first changed path of each prefix:

- `testing_support/change_safety/discovery/closed_world.py`
- `tests/qualification/evol_x/data/exclusion_register_cw12_baseline.v1.json`

The changes came from ARCH-FREEZE commits made after EVOL-X formal closure (be77b3a5f, 2026-11-07): 8d8276c99, 1de7e69ea
(T-IGX-050-N "B3/B4 recovery") and e419b4d5b (T-IGX-077-B). The red gate on HEAD is
`tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_preflight_in_a_fresh_autocrlf_true_clone_reports_only_certifier_blockers`.
That test allows only A-18 codes.

## Answers

### Q1 - Was the T-IGX-077-B / ARCH-FREEZE change already independently audited? No.

- `governance/tickets/T-IGX-077-B.md` has an Operator approval (2026-11-26, OD-CW) and a test contract. It has no
  auditor session, manifest, findings or verdict. `governance/tickets/plans/PLAN_T-IGX-077-B.md` only lists the
  write set and one pytest command.
- No file under `docs/project/maintainers/qualification/` mentions T-IGX-077-B.
- `eqo_closure/EQO_PIN_BIND.json` (`t_igx_077_b` = e419b4d5b) and `EQO_W2_TRAIN_VERIFICATION.md` (1de7e69ea) only
  record that the commits are present and are ancestors of HEAD. That is train bookkeeping, not an IIAC audit.
- Reuse: these records may be cited as provenance in the new audit dossier. They cannot serve as the audit.
  Operator approval of a ticket is not independent audit evidence.

### Q2 - What clears A-11? The preflight has no delta route for A-11 today.

- A-11 is keyed only to the main manifest SHAs (`audited_implementation_sha`, `evidence_publication_sha`) and the
  ladder TES/FINAL rows.
- The `b4_delta_reaudit` precedent is not an A-11 route. It is bound through the certification record
  `resolved_blockers_for_closure[B-4]` (`resolution_kind: INDEPENDENT_REAUDIT`, `reaudit_manifest_digest`,
  `closure_evidence_index_digest`, `certifier_disposition`) and verified by `_reaudit_resolution_errors` /
  `_reaudit_manifest_errors` (lines 1971-2108). It only closes a blocker (A-18 / B-09). It never changes the A-11
  base, and its corrective commits did not touch `EVOL_X_AUDITED_SCOPE`.
- The only route without a code change is a full new certification chain:
  - a new audit of the whole of EVOL-X;
  - new values for all seven manifest SHAs and the four digests;
  - new ladder TES/FINAL rows;
  - a new P2. A-19 has no amendment channel, and P2 is a constant in the code
    (`P2_CERTIFICATION_PUBLICATION_SHA`, line 174), so a scripts/ change is needed anyway;
  - a new B6 record and new closure bindings (Gate B).

  That rebinds the historical audit of a CLOSED stage. It is the heaviest path and it is not recommended.
- Reopening a blocker in the CLOSED certification record does not help: blockers never change A-11.

### Q4 - Is a preflight change needed? Yes: a narrow, evidence-bound scope-delta lane for A-11 (recommended).

Rule: a changed in-scope path passes A-11 only if all of the following hold:

- (a) it is listed by exact path (no prefixes or globs) in a verified post-closure delta (PCD) entry;
- (b) the PCD manifest is an independent IIAC re-audit of that path at SHA D, and the original A-11 base is a strict
  ancestor of D;
- (c) `git diff D HEAD -- <path>` is empty.

Every other path keeps today's A-11 message. If the register is missing, the result is unchanged. If an entry is
invalid, A-11 fails (fail closed).

Why this is not a weakening: the invariant "every in-scope byte at HEAD was independently audited at an exact SHA"
still holds. Only the reference SHA moves, to a later SHA that was itself independently audited and accepted by a
certifier. `EVOL_X_AUDITED_SCOPE`, the ladder checks, P2, A-19, Gate B and all existing test assertions stay
unchanged.

The change itself needs an independent audit (scope S2 below) with adversarial negatives, by a session that is not
the lane implementer.

## Lane specification (implementer, step 2)

- Register `REL_PCD_REGISTER = f"{QUAL}/iiac_evidence/EVOL-X-PCD/PCD_REGISTER.json"`. Entries are evidence in
  `iiac_evidence/EVOL-X-PCD/PCD-<nn>/`. This sits outside `iiac_evidence/EVOL-X/`, so the A-19 evidence layout and
  `_EVIDENCE_DIRS` are untouched. It follows the `EVOL-X-W4-01-REAUDIT` sibling-directory precedent.
- Entry keys, allow-listed (an unknown key fails):
  - `delta_id`;
  - `covered_paths` (exact file paths, each inside an `EVOL_X_AUDITED_SCOPE` prefix);
  - `base_key` (`audited_implementation_sha` | `evidence_publication_sha`);
  - `delta_audited_sha`;
  - `audit_publication_sha`;
  - `evidence_index_path` and `evidence_index_digest`;
  - `manifest_path` and `manifest_digest`;
  - `certifier_disposition` (same keys as `_DISPOSITION_KEYS`).
- Checks reuse the existing verifiers: `validate_manifest_dict`, `_companion_errors`, the session, agent, verdict,
  findings and handoff checks of `_reaudit_manifest_errors` (refactor into a shared helper without changing
  behaviour), and `_verify_index`. Additional checks:
  - manifest `audited_implementation_sha` == `delta_audited_sha`;
  - the base SHA is a strict ancestor of `delta_audited_sha`, which is an ancestor of `audit_publication_sha`, which
    is a strict ancestor of HEAD;
  - the manifest, index, report and findings bytes at HEAD equal their bytes at `audit_publication_sha`;
  - the indexed `audit_scope.json` lists exactly `covered_paths`;
  - certifier `disposition == ACCEPTED` and its digests equal the manifest's.
- Every file the lane reads is added to the verified-input set (A-21 / B-12).
- Docstring: add a "Post-closure scope delta (A-11)" paragraph.
- Tests: append to `tests/unit/qualification/test_evol_x_closure_preflight_b4.py` and keep all existing tests
  unchanged, in particular `test_stale_audit_after_scope_change` and
  `test_product_commit_after_audit_keeps_iiac_mode_while_evol_x_scope_change_still_yields_a11`.
  - Positive: a valid entry clears exactly its path, and a second changed path still yields A-11.
  - Negatives, each of which must still yield A-11:
    1. no register;
    2. a different path;
    3. a directory or prefix in `covered_paths`;
    4. the path changed again after D;
    5. manifest digest mismatch;
    6. manifest bytes edited after `audit_publication_sha`;
    7. auditor session equals implementer session;
    8. verdict `FAIL` or `CONDITIONAL`;
    9. an open blocking finding;
    10. D does not descend from the base;
    11. `audit_publication_sha` equals HEAD;
    12. certifier disposition missing or digest mismatch;
    13. an unknown entry key.
- Never put tests under `tests/qualification/evol_x/`: that is in-scope and would itself trigger A-11.

## Ordered steps

| # | Who (session) | Action | Runs | Operator? |
|---|---|---|---|---|
| 0 | Operator | Decide OD-PCD-1 (lane vs full re-certification; recommended: lane), OD-PCD-2 (one auditor session for S1+S2; recommended: yes), OD-PCD-3 (who commits the auditor and certifier bytes; recommended: the Operator, or a fresh publisher implementer session that is not I, byte-preserving with sha256 checks; the auditor has `may_commit: false`). Allocate ticket `T-IGX-<NN>-A` and write its `Approved:` line. | - | YES |
| 1 | Implementer I (worktree per `/igx-worktree`) | Enumerate the full delta: `git diff --name-only 3c4a641b3e48 HEAD -- <5 audited_implementation_sha prefixes>` and `git diff --name-only bbf3e33bc62a HEAD -- <EVOL_DIR>/evol_x_p03_independent_replay/`. The preflight prints only the first path per prefix. Freeze the list into the ticket plan. | git only | - |
| 2 | Implementer I | Lane plus tests (spec above). Edit scope: the preflight, `test_evol_x_closure_preflight_b4.py`, the ticket and its plan. Commit L with the `Ref:` trailer. | `uv run ruff check <2 py files>`; `uv run pytest tests/unit/qualification/test_evol_x_closure_preflight_b4.py -q --tb=short` | - |
| 3 | Auditor A (new chat, `independent-quality-auditor`; not I and not the sessions behind 8d8276c99, 1de7e69ea or e419b4d5b) | At exact SHA X = L, read-only, write `EVOL-X-PCD/PCD-01/`: `audit_scope.json`, dossier, `findings.json`, `test_matrix.txt`, manifest (v1, same shape as the `b4_delta_reaudit` manifest), handoff record. **S1, path delta `3c4a641b..X`:** check that the CW-12 baseline `accepted_exclusion_ids` equals the ACCEPTED exclusion ids at 3c4a641b (no exclusion widening). Check that removing the unclassified prefixes and adding unknown-import failure only makes the gate stricter. Check that LIM-01..10 and the FRZ-EVOL dispositions remain true; LIM-06 "fail-safe UNCLASSIFIED" is the one to watch. **S2, the lane diff:** run the 13 negatives and try to bypass the lane (adversarial). | One pytest: `uv run pytest tests/unit/qualification/test_evol_x_closure_preflight_b4.py tests/unit/architecture/test_closed_world_tier_gate.py tests/qualification/evol_x/gates/test_evol_x_closed_world_gates.py tests/qualification/evol_x/gates/test_evol_x_closed_world_smoke.py -q --tb=short`. **Only if** the S1 diff touches inventory construction (`build_closed_world_inventory`, node/edge/digest code) rather than tier enforcement or CW-12: also run `uv run pytest tests/qualification/evol_x -q` once, because every certified FRZ-EVOL metric is computed from that inventory. | Handoff confirmation (YES) |
| 4 | Publisher (per OD-PCD-3) | Commit the auditor bytes unchanged. This commit becomes `audit_publication_sha`. | sha256 check against the auditor list | per OD-PCD-3 |
| 5 | Certifier C (new chat, `certification-governance-agent`; not I or A) | Validate the manifest, run the role-separation and manifest validators, write `certifier_disposition`, `EVIDENCE_INDEX.json` and the `PCD_REGISTER.json` entry. The publisher commits these as commit C. | `uv run python scripts/governance/verify_iiac_policy_activation.py --require-in-force` (the corpus must accept the new final manifest) | - |
| 6 | C on HEAD = C | Success gates (below). On failure: BLOCKED, no edits by C. | see below | - |
| 7 | Operator | Run `uv run python -m scripts.governance.igx_gov ticket`, open a draft PR and merge it **without squash or rebase**. `audit_publication_sha` and L are pinned SHAs and must survive the merge. | - | YES |

Re-audit trigger: if any covered path changes on `development` before step 7 merges, restart from step 3 at the new
SHA.

## Success gates (HEAD = C, then again after the merge)

1. `uv run python scripts/qualification/evol_x_closure_publication_preflight.py --gate formal-closure --json`:
   there is no A-11, and `gate_a_pass` and `gate_b_pass` are both true.
2. `verify_iiac_policy_activation.py --require-in-force` exits with 0.
3. `uv run pytest tests/unit/governance/test_evol_x_real_repo_fresh_clone.py -q --tb=short` passes. This is the
   real-repo proof that is red today.

## Risks / escalation triggers

- S1 finds that 1de7e69ea or e419b4d5b invalidates a certified limitation (for example LIM-06) or a FRZ-EVOL
  claim, or the CW-12 baseline differs from the 3c4a641b accepted set. Then the verdict is not PASS, the lane
  cannot help, and this escalates to the Operator: either fix the code (a new ticket) or run a full re-certification
  with a new P2.
- The auditor finds a bypass in the lane. That is an implementer correction loop; then re-audit S2.
- The activation-gate corpus rejects the v1 PCD manifest shape. BLOCKED: choose a v2 manifest with countersignature.
- An auditor auditing the gate that admits its own audit is a mild independence concern (OD-PCD-2). The alternative
  is a second auditor session for S2.
- Possible overlap with the T-IGX-100-A W3.2 decision D0-2 ("A-11 EVOL-X scope guard stays"). The lane keeps the
  guard, but the SDD owner should confirm there is no conflict.
- Residual: every future ARCH-FREEZE change to `testing_support/change_safety/` needs its own PCD-n entry. Tickets
  that touch `EVOL_X_AUDITED_SCOPE` should budget for one.
