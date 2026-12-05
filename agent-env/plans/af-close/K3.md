# AF-CLOSE K3 plan: governance tooling

Intended home: `agent-env/plans/af-close/K3.md`. Plan mode allowed writes to this file only, so the orchestrator copies it.

Read pin: `development` `aabd3925c`. Planning only. No code, test or gate was run for this plan.

## Context

AD-AF-DEVTRAIN (MEP-AF2 Appendix V6) makes `development` the train. From `G2` the held paths freeze: `intergrax/ agents/ applications/ pyproject.toml uv.lock scripts/ .github/` plus the IIAC paths (V6.3). So every K3 script and workflow must land before `G2`.

Consequence for all four items: a `scripts/` defect found after `G2` forces a new `G2`. Code for later rungs must therefore be tested on synthetic git repos now, and take anything that changes after `G2` (criteria, pins, inputs) from `docs/`.

Scope: WL-K3-01..04. Not planned here: WL-K3-05..13 (PT-S05/S06 and drift gate, PT-G01, T-IGX-077 replay, PT-G02, fail-open fixes, ollama ban lists, tenant emitter list, CI env value, ENV record).

`verify_b5_publication_tree` is excluded. K1-F claims it (WL-K1-F-06, product path `intergrax/platform/enterprise_audit/validators.py`). `K1-F.md` did not exist when this plan was researched.

## Rules for every K3 ticket

- Ticket numbers: `T-IGX-078+`, assigned by the orchestrator (078-A is taken). Names `K3-A..K3-F` below are placeholders. K3.2 keeps `T-IGX-052-E`.
- OP-A 4: for `scripts/`, `.github/`, `tests/` the delegate writes `Approved:` after independent REVIEW_PASS. Implementer, reviewer and delegate are three different sessions. Push, PR and merge to origin stay with the Operator.
- No edit under `intergrax/`, `agents/`, `applications/`.
- No edit to any file in `MATERIAL_GOVERNANCE_PATHS` (`scripts/governance/iiac_activation_gate.py:54-68`). MEP section K bans it from now until FCS. This includes `iiac_common.py` and the draft-manifest allowlist.
- One writer for `.github/workflows/**` across all of lane K3.
- Own worktree per ticket, `Ref:` trailer, one pytest at a time (lock file), gate `uv run python -m scripts.governance.igx_gov ticket`.
- `governance-fast` is red now because of ACT-N11 (expected until RB-2). Acceptance uses the ticket's own tests and states this red separately.

## Order and writers

| Step | Writer 1 | Writer 2 |
|---|---|---|
| 1 | K3-A shared held-path module and ladder verifier | K3-B phase-check, plan-digest, package check |
| 2 | K3-D RB-2 readiness | K3-C ECAP runner (needs K3-A merged) |
| 3 | K3-E policy docs (fixes the exception format) | |
| 4 | K3-F held-path guard, last before `G2` (batch B13) | |

K3-A and K3-B follow the master plan batch B12. Lane-wide, all other `.github/` work (WL-K3-05/09/10/12) merges before K3-F.

## K3.1 PFP-ACTIVATE and held-path guard (FRZ-FRZ-10)

**Exists**
- Policy text: roadmap line 2287; ECAP section 2.D (D1-D6); `INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`; `INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md`.
- MEP W5 `T-B7-PFP-ACTIVATE` (rebaseline of both docs); W8 `PFP-VERIFY`. `OD-ENT-08` is done.
- Helpers in `scripts/governance/iiac_common.py`: `PRODUCT_PATH_PREFIXES`, `git_rev_parse`, `git_merge_base_is_ancestor`, `paths_changed_between` (raises on git failure).
- CI: `unit-tests.yml` ignores `docs/**` and `**/*.md` on push, so a push that only edits the IIAC protocol doc runs nothing.

**Gap**
- No ticket, activation record, exception format, NT-FRZ-10-1 gate, held-path guard or machine-readable `G2`.
- ACT-N11 covers the three product prefixes and the material paths only. `pyproject.toml`, `uv.lock`, `.github/` and other scripts are unguarded.
- The existing diff helpers lack `--no-renames`; by git defaults a move out of a held path could hide the source. The K3-F test must prove this case.
- Do not reuse `scripts/ci/git_changed_paths.py`: it returns an empty list when git fails.
- Doc conflicts: the governance doc says ACTIVE for old baseline `a185403d`, while the FRZ matrix has FRZ-FRZ-10 OPEN; `ENT_EVOL_CROSS_STAGE_DECISION_MATRIX.md:29` shows OD-ENT-08 OPEN; the section K allowance for `scripts/` edits after FCS is ended by V6.3.

### Ticket draft K3-E: post-freeze change policy, rebaseline (docs)
- Write: both policy docs, an exception-record template, the activation procedure, ticket and plan. Fix only the conflicts above that sit in these docs; the rest goes to K4.
- Content: contract versioning, deprecation, migration, requalification triggers, escalation; two phases:
  - `FREEZE_HOLD` (`G2` to formal closure): no exception exists. A needed held change means ESCALATION and, if accepted, a new `G2`.
  - `POST_FREEZE`: a held change needs an exception record: `id`, exact `paths` (no globs), change class A/B/C (default C), ADR, review, approval, recertification, base SHA. The doc also defines which paths are frozen in this phase, because the guard code cannot change later.
- Acceptance: the format is complete before K3-F starts; FRZ-FRZ-10 stays OPEN.
- Tests: none (docs); links and doc gates pass.

### Ticket draft K3-F: T-B7-PFP-ACTIVATE held-path guard (code, lands inactive)
- Write: `scripts/governance/verify_held_path_freeze.py`; `tests/unit/governance/test_verify_held_path_freeze.py`; new `.github/workflows/held-path-freeze.yml`; ticket and plan.
- Uses `held_paths.py` from K3-A.
- Pin record: `docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json` (`status`, `phase`, `g2_sha`, `history`, `exceptions`). It is outside the held set, so activation after `G2` is a docs commit.
- Behaviour: inactive prints a notice and exits 0. Active diffs `g2_sha..HEAD` with `--no-renames`. Fails closed on missing history, unknown SHA, non-ancestor, bad record or git error.
- Tamper rule: the guard reads the record's git history. After activation, going back to inactive fails. A new `g2_sha` passes only as an appended entry naming an existing file under `operator_decisions/`. This proves the form, not the authority; authority is a review check.
- Workflow: own file, push and `pull_request`, no `paths-ignore`, `fetch-depth: 0`, the same pinned actions as `unit-tests.yml`.
- Limit: on a direct push, CI detects only after the fact. Making it a required check is an Operator GitHub setting, not part of K3. The orchestrator also runs the CLI before each wave.
- Tests (synthetic repos): NT-FRZ-10-1; rename out of a held path; edit of the IIAC protocol doc only; each held prefix; docs, `tests/` and `governance/tickets/` changes pass; non-ancestor; git failure; inactive; deactivation; silent re-pin; valid and invalid exception; exception ignored in `FREEZE_HOLD`.
- Acceptance: tests pass; inactive run on HEAD exits 0; an active run with a temporary record under `.tmp/` and an older SHA fails and lists the paths; the record is not activated.
- Deps: activation at `G2` (G2.2); required before `R`, `FCS`, `M3`; N11; `LOCK` (via PFP-ACTIVATE, WP12 M3 row); W8 `PFP-VERIFY`.

## K3.2 ECAP executable (DP-54)

**Exists**
- ECAP section 2.C (C1-C5) and section 15 (12 confirmations). DP-54 decided "yes", executable not built, ticket `T-IGX-052-E`.
- `T-IGX-052-D` (docs revision, draft); `T-IGX-052-E` and its plan (scaffold, BLOCKED: needs 052-D merged and Operator authorization; write set open).
- Only EBH-7 checks exist; `test_ebh_7_w8_ecap_l3_gates.py` checks labels and importability.
- Reuse candidates, to be read by the implementer first: `scripts/governance/arch_freeze_b1_closed_world_inventory.py` (C1, has tests); `intergrax/platform/enterprise_audit/changed_since.py` (C4, import only); existing boundary gates (C2).

**Gap**
- No C1-C5 runner, section 14 report generator, section 15 check, C4 baseline rule or M3 identity condition.
- Cycle: the code must precede `G2`; 052-E waits for 052-D; 052-D (via ECAP-REVISION and MANIFESTS) needs final manifests generated from `G2`. WP12 gives ECAP-EXEC no DAG predecessor, so the block is at ticket level only. Question 1.
- MEP:674 still lists DP-54 as open (stale; K4). MEP:202 omits ECAP-EXEC from LOCK while WP12 includes it. WBS and MEP order VBN and ECAP-2C differently; MEP governs.

### Ticket draft T-IGX-052-E (re-planned): data-driven ECAP runner
- Write: `scripts/governance/run_ecap_checks.py`; `tests/unit/governance/test_run_ecap_checks.py`; a criteria map JSON under the qualification docs; ticket and plan (new digest and approval).
- Inputs: `--sha` (full, equal to a clean HEAD), `--baseline-sha` (required for C4, no default), `--criteria`, optional `--g2` (checks product tree equality), `--section15`, `--out` (run output under `.tmp/proof/`).
- Status per item: `PASS`, `FAIL`, `NOT_EVALUATED`, `ATTESTED`. No mechanical evidence means `NOT_EVALUATED`, never PASS. Judgement items (C3 and the judgement parts of C2 and section 15) need an attestation record naming the SHA and an auditor session that is not an implementer.
- Output: JSON and a section 14 report with the scope banner (C5). It never says "certified" and promotes no FRZ row. `NOT_CLAIMED` and `OUTSIDE_FROZEN_SCOPE` never count as PASS.
- Exit 0 only with no `FAIL` and no `NOT_EVALUATED`.
- Tests: missing input gives `NOT_EVALUATED` and non-zero; wrong or dirty SHA; missing baseline; attestation for another SHA or from an implementer; all C1-C5 and all 12 items always listed; banner; deterministic output.
- Acceptance: a dry run at the merge head gives a complete report with no unsupported PASS; DP-54 stays "executable OPEN" until independent review confirms it.
- Deps: code before `G2`; `LOCK`/`M3` (WP12); ECAP-2C at `M3` by a new auditor (not the PT-Q02 one); W8 section 15 confirmation.

## K3.3 Validators and ladder tooling

**Exists**
- `verify_rw_plan_phase_check3.py` with tests. No direct CI step.
- `plan_digest.py`; `verify_plan_approval.py` (digest plus any `Approved:` line; called by `verify_ticket_lifecycle.py`); strict `verify_ticket_approvals.py` (CI on PRs with `--since`; `--all` fails 129 of 233 legacy tickets).
- `verify_arch_freeze_plan_traceability.py` (does not cover MEP, WP12 DAG or ledger).
- Preflight patterns to reuse: `scripts/qualification/evol_x_closure_publication_preflight.py`, `ent_audit_x_formal_closure_preflight.py`.

**Gap**
- Phase-check bug: `red_first_errors` are printed, but the exit code follows `plan_errors` only (lines 434-447). MEP:887 requires rejection.
- No ladder parser or rung check. No check of WP12 DAG, ledger histogram, `SOURCES.sha256` or package consistency (FIND-AF2-08 open).
- N1 expects RB-2 phase rows and pre/post-freeze ENT baseline rows; the ladder file lacks them (docs fix, K4).

### Ticket draft K3-A: held-path module and ladder verifier (WL-K3-03, part 1)
- Write: `scripts/governance/held_paths.py` (one held-path definition, importing `MATERIAL_GOVERNANCE_PATHS` and `PRODUCT_PATH_PREFIXES`; fail-closed `--no-renames` diff); `scripts/governance/verify_arch_freeze_ladder.py`; two test files; ticket and plan.
- Checks:
  - N1: required rows present, each a full SHA or `NOT SET`.
  - N2: every set SHA is an ancestor of `--head`; order `G2` to `R` to `FCS` to `M3`.
  - `diff G2 R` is docs only (question 4).
  - held(`FCS`) equals held(`G2`); `FCS` is a non-merge, docs-only commit.
  - product(`M3`) equals product(`G2`).
  - `M3` = FREEZE_CERTIFICATION = TEST_EXECUTION = IMPLEMENTATION.
- `NOT SET` is allowed unless `--require <rung>`. A later rung set while an earlier one is unset fails.
- Not covered: N3, N5-N8, N10, N12, N13 (auditor or manual). N4 counts belong to the section 15 check; N9 stays with the IIAC activation CLI; N11 is K3-F.
- Tests: one passing and one failing synthetic repo per check; parse of the real ladder at HEAD.
- Acceptance: the real ladder passes with the four rungs unset (any N1 row finding is reported, not hidden); `--require G2` fails today.
- Deps: G2.2, `R`, `FCS`, `M3`, `LOCK`, W8, N13.

### Ticket draft K3-B: phase-check exit, strict digest, package check (WL-K3-03, part 2; 073-E)
- Write: `verify_rw_plan_phase_check3.py` and its tests; `verify_plan_approval.py` (new opt-in `--strict` using `ticket_approval.py`; default unchanged); new `scripts/governance/verify_arch_freeze_package.py` and tests; ticket and plan. `plan_digest.py` stays unchanged.
- Package check: `SOURCES.sha256` entries; WP12 DAG acyclic with no unknown predecessor; node-ledger histogram recount. Report that `SOURCES.sha256` covers a subset of the tracked files.
- Tests: red-first error alone gives non-zero; legacy approval passes by default and fails with `--strict`; hash mismatch; DAG cycle; wrong histogram.
- Acceptance: tests pass; both CLIs run on the real tree with findings recorded; FIND-AF2-08 is closed only by a separate docs record.
- Coordination: GA.1 runs the phase-check now. Merge after GA.3 so the gate tool does not change mid-run. If GA.1 output shows red-first errors, tell the orchestrator before merging. Negative-test IDs are only checked for presence; deeper checks are out of scope.
- Deps: plan and ticket gates for all later waves; `G2` admission; W8.

## K3.4 IIAC RB-2 rebind readiness (no rebind)

**Exists**
- IIAC gate, activation CLI, audit-manifest, role-separation, manifest-artifact and corpus checks, closure lint (it does not understand negation).
- Record: IN_FORCE, `audit_execution_sha` `6d88e7e38`. ACT-N11 diffs from that SHA to HEAD (gate lines 731-740).
- Protocol runbook (lines 113-133) and MEP section L.
- Last rebind helpers are one-offs with pinned SHAs and paths under `iiac_evidence/ARCH-FREEZE/RB-2/activation*`. They stay unchanged as evidence.
- The G0 inventory accepts an ancestor source SHA, so no regeneration is needed.

**Gap**
- No generic preflight, delta generator or two-phase record builder.
- MEP:614 requires all implementers in the handoff; the gate checks one (lines 706-712). The gate file cannot change now (section K), so a separate check is needed.
- Invalid `iiac_audit_session_manifest*.json` drafts need allowlist entries in a material file: keep drafts under `.tmp/`.
- If `audit_execution_sha` differs from the audited SHA, v2 role separation rejects changes under qualification docs, `scripts/governance` and governance tests. Equal SHAs are allowed: use `audit_execution_sha` = corrective SHA = `G2`.
- Stale: `continuation/G2_CHECKLIST_DRAFT.md`, `IIAC_GOVERNANCE_FAST_BLOCKED.md`, `confirm_p8_04_act.py` (expects 6 paths) (K4).

### Ticket draft K3-D: RB-2 preflight and record builder (WL-K3-04)
- First step: verify whether the gate functions accept a repository root. If not, rehearse on a temporary clone under `.tmp/`; never edit the gate.
- Write: `scripts/governance/prepare_iiac_rb2_rebind.py`; `tests/unit/governance/test_prepare_iiac_rb2_rebind.py`; ticket and plan (with the operator runbook).
- `preflight --g2 <sha>` (read-only): ancestry; delta from the record's `audit_execution_sha` to `G2`; material-path drift; draft manifests against the allowlist; handoff lists every implementer and no auditor is among them; closure lint.
- `build-record --phase 1|2 --inputs <json> --out <path>`: no pinned values; writes only to `--out`; refuses the real record path. Phase 1: IN_FORCE with empty activation SHAs. Phase 2: sets them. It writes no Operator or delegate decision text.
- Tests: rehearsal where phase 1 then phase 2 passes the `--require-in-force` checks; missing implementer; auditor equals implementer; non-ancestor; material drift; real-path refusal; real record byte-identical after the run.
- Acceptance: preflight on current HEAD reports readiness findings without writes (HEAD is not labelled `G2`); no manifest, record or ladder change; no rebind.
- Deps: code before `G2`; used by PT-Q03 after PT-Q02 exact PASS at `G2`; phase 2 commit is `R`; then `FCS`. KR-08 (15 known-red nodes, owner PT-Q03) closes at the rebind, not here. OD-AF-12 must be settled first (question 4).

## Verification

Per ticket, one command each:

```powershell
uv run pytest tests/unit/governance/<the ticket's test files>
```

```powershell
uv run ruff check <the ticket's scripts and tests>
```

```powershell
uv run python -m scripts.governance.igx_gov ticket
```

Plus the real-tree CLI run named under acceptance, with output under `.tmp/proof/`. Before `G2`, one integrated run: all new test files together, then ladder and package CLIs and the inactive guard on the merge head. `git diff --name-only` over each K3 merge must show no product or material IIAC path.

Not verifiable before `G2`: live ECAP-2C, the active guard on the real `G2`, the real rebind, and required-check settings.

## Open questions (with recommendation)

1. ECAP: may a re-planned 052-E (data-driven runner) land before `G2` without waiting for 052-D and 052-B, and does OP-A 4 count as its required Operator authorization? Recommend yes to both, recorded explicitly.
2. Guard: no exceptions from `G2` to formal closure, records only post-freeze? Recommend yes.
3. RB-2: accept "all implementers" as a preflight check outside the gate, since the gate file is frozen until FCS? Recommend yes.
4. OD-AF-12 is OPEN in the decision register (line 90) but an RB-2 delegation record cites its closure: reconcile at an Operator sitting before PT-Q03. For `diff G2 R`, recommend "docs only" means `docs/**` plus `governance/tickets/**`.
5. WL-K3-05..13: separate plan? Recommend yes, soon. PT-S05/S06 depend on PT-S04 (after PT-Q03), yet must precede `G2`: recommend landing their `.github/` files before `G2` and leaving the required-check settings for after PT-S04.
