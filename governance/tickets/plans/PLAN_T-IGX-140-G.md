# PLAN T-IGX-140-G - II-W1-07 classify gaps and execution packages

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-07` (`_wt/intergrax/ii-w1-07`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:726). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Dispose all 69 master plan packages using source evidence (MP:730); bind execution scopes, prerequisites, tests, thresholds, rollback and authority; lock the benchmark and environment trial protocol (MP:742). Traceability II-OPR-01, II-OPR-03, II-OPR-04, II-OPR-07.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-02, II-W1-03, II-W1-04 and II-W1-06 accepted (MP:738). II-W1-05 is consumed through II-W1-06.
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DISPOSITIONS.csv` (69 rows)
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_REFINEMENT_RECORDS.md` (W2..W9)
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DEPENDENCY_GRAPH.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_THRESHOLD_LEDGER.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_GAP_RESOLUTION_PLAN.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_CONSUMER_CONTRACT.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_WORKLOAD_ENVELOPE.md`
- `governance/tickets/T-IGX-140-G.md`
- `governance/tickets/plans/PLAN_T-IGX-140-G.md`

Read-only: `intergrax/`, `agents/`, `applications/`, `tests/`. Proof files only under `.tmp/proof/T-IGX-140-G/<run>/`.
Out of scope: product code, tests, dependencies, environment, gate records, register rows, master plan edits.

## Facts to check

Source: II-W1-01 candidate inventory section 1 and test list at 3f24b7bd (unaccepted; hypotheses to replay against the
accepted II-W1-01 output, not evidence). Reachability there is static and over-approximated.

- Resolution of MP:730 against MP:746: all 69 packages get a disposition row, including W0 and W1 ones (recorded with their evidence status, never self-accepted). Detailed refinement records cover W2..W9.
- NOT_FOUND inputs needing a disposition: plan revision/lineage (M06, W3-3), non-progress detector (M07), tool result critic (M18), collaboration envelope (C04), II-OPR-01 consumption contract (C10), sealed benchmark component (W9-2). A NEW classification needs a recorded search and rationale.
- WIRING candidates: Worker goal evaluation, dispatch, budget admission and recovery services; replan port; decision verification pipeline; self-healing orchestrators and compensation; UCL repositories and reader; pattern mining, strategy knowledge and memory consolidation; council deliberation; capacity admission and background work controller; delegation factory; deterministic tail compaction strategy; `AdaptationEngine`, `VerificationLoop`, `PolicyLearningEngine`, `StaticAgentDiscoveryStrategy`, `RuntimeIntelligenceService`, `request_replan`.
- Partial contracts: accepted goal, plan revision, work assignment, progress evidence, recovery proposal, verification result, experience record, resource accounting (C01-C03, C05-C09). Durable AHI approvals are missing (`intergrax/applications/_shared/adaptive_wiring.py:82`).
- All 30 failing or erroring test items of the candidate inventory section 3 (26 pre-existing, 2 environment, 2 unknown), as re-observed by II-W1-03 and II-W1-06, get an owning package or an explicit disposition.
- Required defaults: DEC-04 Budget owner paths and any W4-07/W5-07 split as an approved amendment without renumbering (MP:3415); DEC-05 W7 required telemetry as named W6 outputs; DEC-06 W6 extra mechanisms per ticket; DEC-13 acceptance as hard precondition of every W2+ plan approval; DEC-15 exit-evidence template and thresholds; DEC-18 population custody lock; required infrastructure inside the environment freeze, marked as satisfying or not satisfying W8 acceptance.
- Wave prerequisite table MP:82-91 checked line by line for W2..W9.

## Reproduction commands

Run from the execution worktree, one `uv` process at a time. Search hit counts and exit codes are recorded.

```bash
uv run python -c "import re,pathlib; t=pathlib.Path('governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md').read_text(encoding='utf-8'); ids=re.findall(r'^### (II-W\d-\d\d) ',t,re.M); print(len(ids),len(set(ids)))"
git grep -nE "WorkerRecoveryOrchestrationService|build_decision_verification_pipeline|request_replan" -- intergrax agents applications
uv run python scripts/docs/check_docs_domain_pairs.py
```

## Test contract

The first command must print `69 69`. A graph check (all references resolve, no cycle) is a stdlib script kept under `.tmp/proof/T-IGX-140-G/<run>/` that reads the dependency graph and disposition CSV; its digest and output are recorded and the disposition CSV must hold exactly the 69 ids. No pytest.
Ticket validators: `plan_digest.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py --plan`,
`check_docs_domain_pairs.py`, `uv run python -m scripts.governance.igx_gov ticket`.

## Acceptance

- Each package has one of `REUSE_VERIFIED`, `WIRING_REQUIRED`, `EXTENSION_REQUIRED`, `NEW_CAPABILITY_REQUIRED` or a disposition named by an authorized reviewer (MP:38), with exact tickets, dependencies, tests, write-sets and acceptance; thresholds locked (MP:748).
- Every mandatory W2 prerequisite is available or an authorized sequence amendment precedes W2 (MP:750).
- Negative: reject unknown mandatory prerequisites, circular plan approval, retroactive threshold changes, unexplained NEW classification (MP:752).
- Updated graph acyclic with all references resolving (MP:3464); W1-07 does not accept its own prerequisites (MP:3368); threshold changes before lock keep original obligations with rationale and authority.
- Four-population manifests, custody, blind comparison and contamination acceptance locked before W2 (MP:746, MP:760). Refined consumer contract and workload envelope delivered (see flags). Independently reproduced (MP:754).
- The author of a refinement record does not approve it; the Operator approves the records (DEC-13).
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Provider calls

DEC-29: zero live-provider calls, both before approval and during execution. No live infrastructure. Any need for a live call is an escalation.

## Flags and Operator decisions

- Operator decision (proposed assignment): MP:38 lists a refined consumer contract and a workload envelope as W1 outputs, while the II-W1-07 required outputs (MP:746) name neither. This plan proposes that II-W1-07 owns both.
- Resolved reading, to be confirmed at approval: "all 69 packages" (MP:730) means 69 disposition rows.
- FLAG AC attribution (DEC-27, master plan section 8 row `MP:3238`): the package block names final II-AC-01, but the II-AC-01 row lists only II-W0-01, II-W0-03, II-W0-04, II-W1-04 and II-W9-05. This package supplies inputs only and claims no II-AC-01 evidence.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (push,
merge, gate opening, recording plan approval); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A mandatory prerequisite is missing (authorized sequence or scope amendment); W4-07 depends on future W5-07 (split, MP:86); distributed infrastructure conflicts with the freeze; circular approval; any threshold edit after a failed trial; any needed edit of the master plan or register (separate approved ticket).

## Risk and rollback

Reopen only affected packages and reapprove the changed plan before delegation (MP:758).
