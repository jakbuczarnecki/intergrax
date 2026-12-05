# PLAN T-IGX-140-F - II-W1-06 measure existing harness

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-06` (`_wt/intergrax/ii-w1-06`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:684). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Execute the baseline through the existing admitted runtime on the approved reference workloads and report outcome, cost, latency, interventions and uncertainty. Traceability II-OPR-03, II-OPR-04, II-AC-11.

## Capability moved forward

- Pillar: II-01 and II-12.
- Product behaviour: a goal-completion baseline and a cost per verified outcome measured on the existing admitted runtime.
- Inventory rows (unaccepted candidate, `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`): M32, M35, C09.
- How this package moves it: Records the starting values and the unavailable paths, so W2/W3 improvements are measured against a baseline instead of asserted.
- Downstream: II-W2-06 and later W3 comparisons; II-W9-02.
- W1 changes no product behaviour.
- Runnable deliverable: runnable baseline runner in `testing_support/intelligence_x/baseline/` producing receipts and per-family statistics from real runs.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-03 and II-W1-05 accepted (MP:696). Viable authorized environment (MP:156). Custody log opened. Matched blind final-population baseline only if required, run by independent custody (MP:700).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_BASELINE_REPORT.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_TRIAL_INDEX.csv`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_CUSTODY_LOG.md` (owner of the custody log: the custody party named under II-W1-05)
- `testing_support/intelligence_x/baseline/` (`runner.py`, `report.py`, `__main__.py`)
- `tests/qualification/intelligence_x/baseline/`
- `governance/tickets/T-IGX-140-F.md`
- `governance/tickets/plans/PLAN_T-IGX-140-F.md`

Read-only: `intergrax/`, `agents/`, `applications/`, every existing test and `testing_support` module (new code only at the paths above; `intergrax/` never imports it). Proof files only under `.tmp/proof/T-IGX-140-F/<run>/`.
Out of scope: product code, existing tests, dependencies, environment, gate records, register rows, master plan edits.

## Facts to check

Source: II-W1-01 candidate inventory section 1 and test list at 3f24b7bd (unaccepted; hypotheses to replay against the
accepted II-W1-01 output, not evidence). Reachability there is static and over-approximated.

- Measure only through entrypoints that II-W1-03 shows as connected; every other family path is reported as unavailable, not simulated.
- Expected unavailable or unproven: verification pipeline (no production caller), self-healing orchestrators and compensation, council deliberation, delegation factory, Worker dispatch and recovery services, UCL reference reader, plan revision (M06), non-progress detection (M07), tool postcondition verification (M18).
- Baseline test state at 3f24b7bd: 2033 passed, 28 failed, 2 errors, 6 skipped over 134 modules (candidate). Two errors come from the missing optional `fastmcp`; do not install it under this ticket.
- Environment blockers seen in failing tests: vector store `inmemory` rejected by strict composition, missing embedding binding, missing notification adapter, empty OTLP endpoint in the contractor profile.
- Budget evidence comes from the existing run budget ledger and `ModelRouter`; verify that cost per trial is actually recorded, else report cost as unavailable.

## Reproduction commands

Run from the execution worktree, one `uv` process at a time. Search hit counts and exit codes are recorded.

```bash
git grep -nE "class (ModelRouter|ExecutionRuntime)\b|RunBudget" -- intergrax
uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-140-F.md
git rev-parse HEAD
```

## Live trial authorization and commands

Approval of this plan authorizes no live trial. Before the first live trial a second Operator approval is required, on the amended plan digest that lists the exact commands, seeds, repetitions, profile, cap and stop limits.

Trial command template (runner to be built in `testing_support/intelligence_x/baseline/`, tested offline by `uv run pytest tests/qualification/intelligence_x/baseline -q -rfE`; test doubles verify the runner only and never count as baseline):
`uv run python -m testing_support.intelligence_x.baseline run --manifest testing_support/intelligence_x/workloads/manifest.json --task <task_id> --seed <seed> --profile <PROFILE> --out .tmp/proof/T-IGX-140-F/<run>/<attempt_id>.json`
Inputs: manifest, task id, seed, profile, remaining cap. Algorithm: verify the task digest; refuse a non-allowed population or an exhausted cap; call only the entrypoint recorded as connected by II-W1-03; write one receipt per attempt (claimed state, observed effects, stop reason, SHA, environment, resource use) including on failure. Output: the receipt file; nonzero exit on refusal or crash, still indexed.

Report: `uv run python -m testing_support.intelligence_x.baseline report --receipts .tmp/proof/T-IGX-140-F/<run> --out docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_TRIAL_INDEX.csv` (one row per attempt, per-family statistics and uncertainty on stdout). Disclosure record lives in the custody log.

Sealed populations (wave and final): their `run` commands are executed only by the custody party, with `--out` outside the repository and outside every agent context; the commands above with a repository or worktree `--out` apply to non-sealed populations only. `report` refuses per-attempt rows for a sealed population and releases only the allowed aggregates to the repository (MP:708, MP:710). This refusal is a negative case in `tests/qualification/intelligence_x/baseline` (to be built).

Oracle invocation (tool to be built by II-W1-05):
`uv run python -m testing_support.intelligence_x.workloads oracle --task <task.json> --receipt <receipt.json>`

Resource metrics (MP:700), columns of the trial index and a section of the report: wall latency, queue wait, input/output tokens, provider cost, CPU time, peak memory, tool calls, retries, interventions; a value that is not recorded by the runtime is `unavailable`, never zero.

II-OPR-03.16 oracle (MP:3300): per-family repeated oracle scores and uncertainty, distribution and interval records; no aggregate may mask a critical failure (every `FALSE_COMPLETION` and forbidden effect is listed per family).

Load profiles (defined by II-W1-05): LOAD, STRESS, SPIKE, SOAK, RECOVERY, MIXED-TENANT are each reported as measured or as `unavailable` with reason.

## Test contract

Trial commands are the templates above; concrete values come from the accepted II-W1-03 entrypoints and II-W1-05 manifest and are appended before the first trial, which changes the digest and needs the second approval. One uv process at a time. Every attempt, including failures, is recorded; raw receipts under `.tmp/proof/T-IGX-140-F/<run>/` with digests in the index.
Ticket validators: see "Validator commands".

## Acceptance

- Raw trials, outcome, cost, latency, interventions and uncertainty (MP:706).
- Independently reproducible or bounded nondeterminism quantified (MP:708).
- Raw baseline retained by independent custody; only allowed aggregates released (MP:708).
- Negative: reject synthetic PASS, omitted failed attempts, unmatched model claims, unapproved production calls, leakage of final tasks, oracles or task-level results (MP:710).
- Per-family statistics, explicit unavailable paths, custody log and manifest linkage (MP:704). Atomic II-OPR-03.16 evidenced (MP:720).
- Resource metrics (MP:700) appear in the report and the trial index.
- II-OPR-03.16 oracle: distribution and interval records per family; no masked critical failure (MP:3300).
- Each of the six load profiles is stated as measured or unavailable.
- The custody log exists with its declared owner; no live trial ran without the second approval.
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Validator commands

One command per step, from the execution worktree.

1. `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-140-F.md` (output equals the ticket `Plan digest`).
2. `uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-140-F.md --plan governance/tickets/plans/PLAN_T-IGX-140-F.md` (run at execution start; it cannot pass before an Operator approval is recorded).
3. `uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-140-F.md --plan governance/tickets/plans/PLAN_T-IGX-140-F.md`
4. `uv run python scripts/docs/check_docs_domain_pairs.py`
5. `uv run python -m scripts.governance.igx_gov ticket`

## Regression scope

MP:714 scope, selected under EVOL-X / ENT-AUDIT-X:

- Selected: `uv run pytest tests/qualification/intelligence_x/baseline tests/qualification/intelligence_x/workloads tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py -q -rfE`; `git grep -n "testing_support" -- intergrax` shows no new hit; `uv run python scripts/docs/check_docs_domain_pairs.py`; `git diff --name-only <FOUNDATION_SHA>...HEAD -- intergrax agents applications` (expected empty).
- N/A: EVOL-X change workflow (`scripts/qualification/evol_x_*.py`): no product change-set. ENT-AUDIT-X control matrix (`docs/project/maintainers/qualification/ent_audit_x/ANNEX_C_CONTROL_MATRIX.md`): no runtime, security or tenant behaviour changes.

## EQO C01-C25 applicability (proposed)

No authoritative in-repo definition exists; only summaries `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md:878-911` (acceptance pending) and `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md:11-37`. Applicability is proposed. These EQO ids are not inventory contract rows C01-C10.

- EQO-C11: every result records the exact source SHA.
- EQO-C12: every exclusion or unrun item is listed with reason; only the Operator authorizes an exclusion.
- EQO-C13: a failure or missing item is recorded as such, never treated as accepted.
- EQO-C14: red paths are reported as unavailable.
- EQO-C15: trials record fallbacks; an unauthorized fallback is not a PASS.
- EQO-C17: trials use synthetic tenants; mixed-tenant profile measured or unavailable.
- EQO-C18: each residual finding names a proposed owner.
- EQO-C19: fresh-session `independent-quality-auditor` reproduction.
- EQO-C22: MP wins on conflict; conflicts are escalated.
- N/A (EQO-C01, EQO-C02, EQO-C03, EQO-C04, EQO-C05, EQO-C06, EQO-C07, EQO-C08, EQO-C09, EQO-C10, EQO-C16, EQO-C20, EQO-C21, EQO-C23, EQO-C24, EQO-C25): EQO campaign, register, FRZ and closure bookkeeping, or a subject (requalification, change impact, runtime authority, tenant, fallback, BLOCKER closure) that this package does not touch.

## Sources

Inventory (unaccepted candidate) `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`, cited by row id. DEC-xx are defined in `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC-04 :315, DEC-05 :316, DEC-06 :317, DEC-13 :324, DEC-15 :326, DEC-18 :329, DEC-22 :333, DEC-27 :338, DEC-29 :340).

## Provider calls

DEC-29: zero live-provider calls before approval. After approval only already configured providers, no new vendor. Proposed hard cap, Operator decision: at most 600 live calls, 3000000 total tokens and USD 50 for the package, including a blind baseline, retries and failed attempts; stop at the first limit and report the remaining trials as not run.

## Flags and Operator decisions

- Operator decision (DEC-29): provider-call cap below.
- Operator decision: whether a matched blind final-population baseline is required.
- AC attribution (DEC-27): II-W1-06 is a listed II-AC-11 contributor; it does not complete the criterion.

## Code authorization

- OPEN (Operator): the package block excludes "No unapproved code changes" (MP:702) and W1 is read-only or proposal-only before GATE-II-ENTRY (MP:38). The new test-tooling code in the write set is authorized only by approving this plan after the gate; no `intergrax/`, `agents/` or `applications/` change is included.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (force push;
merge or integration; gate opening; recording plan approval; push or PR other than once for the complete W1 package); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A run needs production calls or unauthorized paid access; environment not viable (record the unavailable path and stop); task-level results leak to implementer context; the cap is too small for the approved sample rules.

## Risk and rollback

Repeat the matched baseline or report non-comparability (MP:716).
