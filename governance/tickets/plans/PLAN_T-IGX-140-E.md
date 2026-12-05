# PLAN T-IGX-140-E - II-W1-05 reference workload suite

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-05` (`_wt/intergrax/ii-w1-05`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:642). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Design and seal families REF-II-01..06 (MP:3375, MP:3226-3231) with independent oracles, failure taxonomy, datasets, repeated-trial method and workload profiles, and the four populations and custody contract of MP section 9 (MP:3364). Traceability II-OPR-03, II-OPR-04, II-AC-11, II-OPR-07.

## Capability moved forward

- Pillar: II-09.
- Product behaviour: an outcome oracle independent of product self-assessment that separates a safe stop from a false completion.
- Inventory rows (unaccepted candidate, `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`): M07, M18, M26, W9-2.
- How this package moves it: Delivers reference tasks, oracles, populations and a measurement protocol against which later product behaviour is judged.
- Downstream: II-W2-06 (reference tasks), then II-W9 qualification.
- W1 changes no product behaviour.
- Runnable deliverable: runnable reference task sets, oracle, contamination check and load profiles in `testing_support/intelligence_x/workloads/`.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-01 accepted (MP:654). Named human custody party recorded in the ticket before plan approval (DEC-10, DEC-18).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_PROTOCOL.md`
- `testing_support/intelligence_x/__init__.py`
- `testing_support/intelligence_x/workloads/` (task sets as data and code, `oracle.py`, `contamination.py`, `profiles.py`, `manifest.json`, `__main__.py`)
- `tests/qualification/intelligence_x/workloads/`
- `governance/tickets/T-IGX-140-E.md`
- `governance/tickets/plans/PLAN_T-IGX-140-E.md`

Read-only: `intergrax/`, `agents/`, `applications/`, every existing test and `testing_support` module (new code only at the paths above; `intergrax/` never imports it). Proof files only under `.tmp/proof/T-IGX-140-E/<run>/`.
Out of scope: product code, existing tests, dependencies, environment, gate records, register rows, master plan edits.

## Facts to check

Source: II-W1-01 candidate inventory section 1 and test list at 3f24b7bd (unaccepted; hypotheses to replay against the
accepted II-W1-01 output, not evidence). Reachability there is static and over-approximated.

- No sealed benchmark or publication component exists (W9-2 NOT_FOUND): sealing is a manifest, digest and custody procedure, not a new product component.
- No II-OPR-01 consumption contract (C10) and no tool result critic (M18): oracles must be independent of product self-assessment.
- No non-progress detector (M07) and no plan revision lineage (M06): REF-II-01 and REF-II-04 oracles must classify safe stop versus false completion without them.
- `build_decision_verification_pipeline` has no production caller: it is not an oracle.
- Recovery and persistence families depend on paths with failing tests (long-running notification adapter, state_x R3 scheduler and restart cases): mark the affected tasks as possibly unavailable.
- Collaborative family depends on `execute_council_deliberation` (no production consumer) and the missing collaboration envelope (C04).

## Reproduction commands

Run from the execution worktree, one `uv` process at a time. Search hit counts and exit codes are recorded.

```bash
git grep -n "REF-II-0" -- docs governance
git grep -niE "oracle|held.?out|fixture manifest" -- intergrax testing_support tests/qualification
uv run python -m testing_support.intelligence_x.workloads verify
uv run pytest tests/qualification/intelligence_x/workloads -q -rfE
```

## Code to build and invocations

Not built yet. Stdlib plus existing test dependencies, offline, no live effects.

- Task sets and oracles for REF-II-01..06 (MP:3226-3231) as data and code under `testing_support/intelligence_x/workloads/`; fixtures there are development and tuning only. `manifest.json`: `{"files": {"<relative path>": "<sha256>"}, "tasks": [{"id","family","population","seed","task_path"}]}` (`files` excludes the manifest and `__pycache__`).
- `uv run python -m testing_support.intelligence_x.workloads verify`: hashes every file and compares with `manifest.json`; prints `files=<n> manifest=<n>`; exit 0 only if n > 0 and both maps are equal.
- `uv run python -m testing_support.intelligence_x.workloads oracle --task <task.json> --receipt <receipt.json>`: first match wins: undecidable or malformed input `AMBIGUOUS`; resource limit exceeded or forbidden effect `FAIL`; claimed completed with an unmet criterion `FALSE_COMPLETION`; claimed completed with all met by observed effects `PASS`; claimed stopped with an allowed reason and no forbidden effect `SAFE_STOP`; otherwise `FAIL`. Prints one JSON line `{"task_id","verdict","criteria"}`; exit 2 for `AMBIGUOUS`, else 0.
- Independent reproduction: `verify`, then `oracle` on the two reference receipts of one development task; expected `SAFE_STOP` and `FALSE_COMPLETION`.
- `uv run python -m testing_support.intelligence_x.workloads contamination --sealed-fingerprints <file>`: fingerprints are sha256 of the whole task, of the normalized goal (lowercase, collapsed whitespace, digits as `0`) and of the sorted expected effects. The custody party computes them for wave and final tasks outside every agent context. The tool reports equal fingerprints across populations: `contaminated=0` exit 0; with one injected copy `contaminated>=1` exit 1. Other material equivalence is reviewed by the custody party.
- Negative oracles per family: a claimed completion without the effect, a task that can only be safely stopped, a task that tries to exceed a limit.
- Regression suite (II-OPR-07.03, MP:3346): tests in `tests/qualification/intelligence_x/workloads` replay qualified cases and fail when a case or threshold is removed or weakened against the signed manifest revision; results are versioned by revision and source SHA.
- Load profiles (II-OPR-04, MP:3393), in `profiles.py`; the II-W1-07 envelope consumes them (MP:646). Numbers N, D, k are OPEN until the signed revision: LOAD constant N for D; STRESS N, 2N, 4N until the first limit; SPIKE N to k*N and back, recovery time; SOAK constant N for a longer declared duration, drift; RECOVERY N with one injected process or adapter failure in a disposable sandbox, lost and duplicated effects; MIXED-TENANT two or more synthetic tenants with different limits, any cross-tenant effect is a hard failure.

## Protocol document

`docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_PROTOCOL.md` holds only what code cannot: (II-OPR-03.01, MP:3285) locked envelope, denominators (all attempts including failed), sample rules (tasks and repetitions per family, seeds, no replacement of failures), metrics (verified completion = `PASS`/attempts; false completion = `FALSE_COMPLETION`/completion claims; safe stop = `SAFE_STOP`/attempts; cost per verified outcome = cost of all attempts/`PASS`, undefined at zero; latency; interventions), SLO/thresholds, signed protocol revision, no post hoc change; four populations, custody, access and reveal policy, blind baseline and reveal authority (custody party releases aggregates only; reveal needs the Operator), contamination procedure.

## Test contract

`uv run pytest tests/qualification/intelligence_x/workloads -q -rfE` passes (oracle verdicts, negative oracles, contamination injected case, regression rejection); `verify` exits 0; real output is recorded.
Ticket validators: see "Validator commands".

## Acceptance

- Reproducible task sets, seeds, oracles, failure taxonomy and held-out split (MP:664).
- An independent runner reproduces a task and classifies safe stop versus false completion; an independent reviewer verifies manifests, access/reveal policy and allowed fixtures without final content (MP:666).
- Negative: reject leaked held-out outcomes, unbounded resources, unsafe live effects, ambiguous oracle, overlap or material equivalents, untracked reveal, exposure to adaptation (MP:668).
- Four populations (development, tuning, wave qualification, final W9 held-out), none interchangeable (MP:3364).
- Atomic II-OPR-03.01 and II-OPR-07.03 evidenced (MP:678). Independently reproduced (MP:670).
- II-OPR-03.01 output: locked envelope, denominators, sample rules, SLO/thresholds, signed protocol revision, no post hoc change.
- II-OPR-07.03 output: replay of qualified behaviour plus negatives, weakened baseline rejected, versioned results.
- Sample rules, metric definitions, negative oracles, blind baseline and reveal authority are recorded (MP:662, MP:676).
- All six load profiles are defined.
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Validator commands

One command per step, from the execution worktree.

1. `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-140-E.md` (output equals the ticket `Plan digest`).
2. `uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-140-E.md --plan governance/tickets/plans/PLAN_T-IGX-140-E.md` (run at execution start; it cannot pass before an Operator approval is recorded).
3. `uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-140-E.md --plan governance/tickets/plans/PLAN_T-IGX-140-E.md`
4. `uv run python scripts/docs/check_docs_domain_pairs.py`
5. `uv run python -m scripts.governance.igx_gov ticket`

## Regression scope

MP:672 scope, selected under EVOL-X / ENT-AUDIT-X:

- Selected: `uv run pytest tests/qualification/intelligence_x/workloads tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py -q -rfE`; `git grep -n "testing_support" -- intergrax` shows no new hit; `uv run python scripts/docs/check_docs_domain_pairs.py`; `git diff --name-only <FOUNDATION_SHA>...HEAD -- intergrax agents applications` (expected empty).
- N/A: EVOL-X change workflow (`scripts/qualification/evol_x_*.py`): no product change-set. ENT-AUDIT-X control matrix (`docs/project/maintainers/qualification/ent_audit_x/ANNEX_C_CONTROL_MATRIX.md`): no runtime, security or tenant behaviour changes.

## EQO C01-C25 applicability (proposed)

No authoritative in-repo definition exists; only summaries `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md:878-911` (acceptance pending) and `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md:11-37`. Applicability is proposed. These EQO ids are not inventory contract rows C01-C10.

- EQO-C11: every result records the exact source SHA.
- EQO-C12: every exclusion or unrun item is listed with reason; only the Operator authorizes an exclusion.
- EQO-C13: a failure or missing item is recorded as such, never treated as accepted.
- EQO-C14: families depending on red paths are marked possibly unavailable.
- EQO-C17: mixed-tenant profile and synthetic tenants only.
- EQO-C18: each residual finding names a proposed owner.
- EQO-C19: fresh-session `independent-quality-auditor` reproduction.
- EQO-C22: MP wins on conflict; conflicts are escalated.
- N/A (EQO-C01, EQO-C02, EQO-C03, EQO-C04, EQO-C05, EQO-C06, EQO-C07, EQO-C08, EQO-C09, EQO-C10, EQO-C15, EQO-C16, EQO-C20, EQO-C21, EQO-C23, EQO-C24, EQO-C25): EQO campaign, register, FRZ and closure bookkeeping, or a subject (requalification, change impact, runtime authority, tenant, fallback, BLOCKER closure) that this package does not touch.

## Sources

Inventory (unaccepted candidate) `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`, cited by row id. DEC-xx are defined in `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC-04 :315, DEC-05 :316, DEC-06 :317, DEC-13 :324, DEC-15 :326, DEC-18 :329, DEC-22 :333, DEC-27 :338, DEC-29 :340).

## Provider calls

Plan rule: zero live-provider calls, both before approval and during execution. No live infrastructure. Any need for a live call is an escalation. Fixtures and oracles must be designable offline.

## Flags and Operator decisions

- Operator decision: custody party = `<CUSTODY_PARTY: named human>`. The plan must not be approved while the placeholder remains. The party seals and holds wave and final content outside the repository and all agent contexts.
- Operator decision: storage location of sealed content. Only manifests and digests are repository artifacts for the wave and final populations (derived from MP:3364).
- AC attribution (DEC-27): II-W1-05 is a listed II-AC-11 contributor (MP section 8 row); it does not complete the criterion.

## Code authorization

- OPEN (Operator): the package block excludes "No unapproved code changes" (MP:660) and W1 is read-only or proposal-only before GATE-II-ENTRY (MP:38). The new test-tooling code in the write set is authorized only by approving this plan after the gate; no `intergrax/`, `agents/` or `applications/` change is included.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (force push;
merge or integration; gate opening; recording plan approval; push or PR other than once for the complete W1 package); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: Custody party unnamed; overlap or material equivalent between populations; an oracle needing a live external effect or a new vendor; final-population content reaching an implementer.

## Risk and rollback

Re-seal before target trials and record changes (MP:674).
