# PLAN T-IGX-140-F - II-W1-06 measure existing harness

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-06` (`_wt/intergrax/ii-w1-06`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:684). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Execute the baseline through the existing admitted runtime on the approved reference workloads and report outcome, cost, latency, interventions and uncertainty. Traceability II-OPR-03, II-OPR-04, II-AC-11.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-03 and II-W1-05 accepted (MP:696). Viable authorized environment (MP:156). Custody log opened. Matched blind final-population baseline only if required, run by independent custody (MP:700).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_BASELINE_REPORT.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_TRIAL_INDEX.csv`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-06_DISCLOSURE_LOG.md`
- `governance/tickets/T-IGX-140-F.md`
- `governance/tickets/plans/PLAN_T-IGX-140-F.md`

Read-only: `intergrax/`, `agents/`, `applications/`, `tests/`. Proof files only under `.tmp/proof/T-IGX-140-F/<run>/`.
Out of scope: product code, tests, dependencies, environment, gate records, register rows, master plan edits.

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

## Test contract

Trial commands do not exist yet: they come from the accepted II-W1-03 entrypoints and II-W1-05 manifest. Before the first trial the exact commands, seeds, repetitions, profile and stop limits are appended to this plan, which changes the digest and needs reapproval. One uv process at a time. Every attempt, including failures, is recorded; raw receipts under `.tmp/proof/T-IGX-140-F/<run>/` with digests in the index.
Ticket validators: `plan_digest.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py --plan`,
`check_docs_domain_pairs.py`, `uv run python -m scripts.governance.igx_gov ticket`.

## Acceptance

- Raw trials, outcome, cost, latency, interventions and uncertainty (MP:706).
- Independently reproducible or bounded nondeterminism quantified (MP:708).
- Raw baseline retained by independent custody; only allowed aggregates released (MP:708).
- Negative: reject synthetic PASS, omitted failed attempts, unmatched model claims, unapproved production calls, leakage of final tasks, oracles or task-level results (MP:710).
- Per-family statistics, explicit unavailable paths, custody log and manifest linkage (MP:704). Atomic II-OPR-03.16 evidenced (MP:720).
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Provider calls

DEC-29: zero live-provider calls before approval. After approval only already configured providers, no new vendor. Proposed hard cap, Operator decision: at most 600 live calls, 3000000 total tokens and USD 50 for the package, including a blind baseline, retries and failed attempts; stop at the first limit and report the remaining trials as not run.

## Flags and Operator decisions

- Operator decision (DEC-29): provider-call cap below.
- Operator decision: whether a matched blind final-population baseline is required.
- AC attribution (DEC-27): II-W1-06 is a listed II-AC-11 contributor; it does not complete the criterion.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (push,
merge, gate opening, recording plan approval); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A run needs production calls or unauthorized paid access; environment not viable (record the unavailable path and stop); task-level results leak to implementer context; the cap is too small for the approved sample rules.

## Risk and rollback

Repeat the matched baseline or report non-comparability (MP:716).
