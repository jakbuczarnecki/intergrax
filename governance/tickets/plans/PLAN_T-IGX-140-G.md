# PLAN T-IGX-140-G - II-W1-07 classify gaps and execution packages

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-07` (`_wt/intergrax/ii-w1-07`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:726). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Dispose all 69 master plan packages using source evidence (MP:730); bind execution scopes, prerequisites, tests, thresholds, rollback and authority; lock the benchmark and environment trial protocol (MP:742). Traceability II-OPR-01, II-OPR-03, II-OPR-04, II-OPR-07.

## Capability moved forward

- Pillar: II-09 and II-01 (W2 unblockers); II-02 (W3).
- Product behaviour: minimum verification of an outcome (M26, W2-5) and an accepted goal revision (C01, M01) before W2; plan revision with preserved valid work (M06, C02, W3-3) before W3.
- Inventory rows (unaccepted candidate, `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`): M26, W2-5, C01, M01, M06, C02, W3-3.
- How this package moves it: Turns each gap into an exact disposition, ticket, dependency, test, write-set and threshold, so implementation can be delegated.
- Downstream: the W2 packages up to II-W2-06 and the W3 planning packages.
- W1 changes no product behaviour.
- Runnable deliverable: runnable dependency-graph and disposition checker in `testing_support/intelligence_x/gap/`, plus executable W2 ticket inputs.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-02, II-W1-03, II-W1-04 and II-W1-06 accepted (MP:738). II-W1-05 is consumed through II-W1-06.
- II-W1-05 (T-IGX-140-E) accepted: it lands `testing_support` first.
- Execution order in the W1 package (orchestrator decision 2026-12-05; master plan dependencies bind): E (II-W1-05) -> C (II-W1-03) -> B and D (II-W1-02, II-W1-04, minimal) -> F (II-W1-06) -> G (II-W1-07).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DISPOSITIONS.csv`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_REFINEMENT_RECORDS.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_PROTOCOL_LOCK.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DEPENDENCY_EDGES.csv`
- `testing_support/intelligence_x/gap/` (`graph_check.py`, `__main__.py`)
- `tests/qualification/intelligence_x/gap/`
- `governance/tickets/T-IGX-140-G.md`
- `governance/tickets/plans/PLAN_T-IGX-140-G.md`

Read-only: `intergrax/`, `agents/`, `applications/`, every existing test and `testing_support` module (new code only at the paths above; `intergrax/` never imports it). Proof files only under `.tmp/proof/T-IGX-140-G/<run>/`.
Out of scope: product code, existing tests, dependencies, environment, gate records, register rows, master plan edits.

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

## Required record content and protocol lock

- Every refinement record states rollback and authority (MP:742), and classifies each prerequisite as existing prerequisite, earlier package, same-wave edge or optional extension, with source and test evidence (MP:80). An absent mandatory prerequisite blocks the package; an optional extension never silently becomes a prerequisite.
- `II-W1-07_REFINEMENT_RECORDS.md` contains, as sections, the threshold ledger, gap resolution plan, refined consumer contract and workload envelope. For each W2 package it gives an executable ticket input: write-set paths, test commands, dependencies, acceptance, rollback, authority.
- The workload envelope consumes the workload profiles defined by II-W1-05 (MP:646, MP:3393); it does not redefine them.
- `II-W1-07_PROTOCOL_LOCK.md` locks the benchmark protocol (references and digests of the II-W1-05 measurement protocol, manifests, custody, blind comparison, contamination acceptance) and the environment trial protocol (MP:742).
- Environment qualification refinement (MP:3401-3409), with task, observable acceptance, hard failure, thresholds and sample rules for each of five trial families: bounded documentation/code fixture; recovery; context continuity; governance and role boundary; efficiency. No trial is run by this package.

## Graph check

Script to be built by this package: `testing_support/intelligence_x/gap/graph_check.py` (stdlib), tested by `uv run pytest tests/qualification/intelligence_x/gap -q -rfE` including a cycle, an unresolved reference, a missing package and a missing mandatory package edge.
Inputs: `II-W1-07_DEPENDENCY_EDGES.csv` with header `from,to,kind,source` (`from` is the prerequisite, `to` the dependent; `kind` is `package` or `procedural`; `source` is an MP line) ; `II-W1-07_DISPOSITIONS.csv` with column `package_id`; the master plan.
Algorithm: (1) read the 69 package ids from the `### II-Wn-nn` headings; dispositions must hold exactly these, once each; (2) parse the section 12 table (MP:3421-3456) into procedural edges; the CSV `procedural` edges must equal that set; every node there without a producer (external authorized input) is a root; (3) derive the expected `package` edges from the "Explicit dependencies" field of every `### II-Wn-nn` block, plus `ENTRY-Wn` -> each package of wave n (MP:3419) and `AC-14-RECORD` -> `II-W9-08` (MP:3458); the CSV `package` edges must equal that set; (4) every `from` and `to` is a package id or a section 12 node; (5) topological sort over all edges.
Invocation: `uv run python -m testing_support.intelligence_x.gap docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DEPENDENCY_EDGES.csv docs/project/maintainers/qualification/intelligence_x/w1/II-W1-07_DISPOSITIONS.csv governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md`
Expected output: `packages=69 nodes=<n> edges=<m> unresolved=0 procedural_mismatch=0 package_mismatch=0 cycles=0`, exit 0; any nonzero counter exits 1.

## Test contract

The first command must print `69 69`. The gap tests pass and the graph check gives the expected output above; real output is recorded.
Ticket validators: see "Validator commands".

## Acceptance

- Each package has one of `REUSE_VERIFIED`, `WIRING_REQUIRED`, `EXTENSION_REQUIRED`, `NEW_CAPABILITY_REQUIRED` or a disposition named by an authorized reviewer (MP:38), with exact tickets, dependencies, tests, write-sets and acceptance; thresholds locked (MP:748).
- Every mandatory W2 prerequisite is available or an authorized sequence amendment precedes W2 (MP:750).
- Negative: reject unknown mandatory prerequisites, circular plan approval, retroactive threshold changes, unexplained NEW classification (MP:752).
- Updated graph acyclic with all references resolving (MP:3464); W1-07 does not accept its own prerequisites (MP:3368); threshold changes before lock keep original obligations with rationale and authority.
- Protocol lock output present: benchmark and environment trial protocol (MP:742).
- Environment qualification refinement covers the five trial families (MP:3401-3409).
- Every refinement record has rollback, authority and per-prerequisite classification with source/test evidence (MP:80, MP:742).
- Four-population manifests, custody, blind comparison and contamination acceptance locked before W2 (MP:746, MP:760). Refined consumer contract and workload envelope delivered (see flags). Independently reproduced (MP:754).
- The author of a refinement record does not approve it; the Operator approves the records (DEC-13).
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Validator commands

One command per step, from the execution worktree.

1. `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-140-G.md` (output equals the ticket `Plan digest`).
2. `uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-140-G.md --plan governance/tickets/plans/PLAN_T-IGX-140-G.md` (run at execution start; it cannot pass before an Operator approval is recorded).
3. `uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-140-G.md --plan governance/tickets/plans/PLAN_T-IGX-140-G.md`
4. `uv run python scripts/docs/check_docs_domain_pairs.py`
5. `uv run python -m scripts.governance.igx_gov ticket`

## Regression scope

MP:756 scope, selected under EVOL-X / ENT-AUDIT-X:

- Selected: `uv run pytest tests/qualification/intelligence_x/gap tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py -q -rfE`, the 69-id count and the graph check; `uv run python scripts/docs/check_docs_domain_pairs.py`; `git diff --name-only <FOUNDATION_SHA>...HEAD -- intergrax agents applications` (expected empty).
- N/A: EVOL-X change workflow (`scripts/qualification/evol_x_*.py`): no product change-set. ENT-AUDIT-X control matrix (`docs/project/maintainers/qualification/ent_audit_x/ANNEX_C_CONTROL_MATRIX.md`): no runtime, security or tenant behaviour changes.

## EQO C01-C25 applicability

Bound to the classification accepted by the EQO owner in `governance/tickets/T-IGX-079-F.md` R6, proposal `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` section 6.0.2: REQUIRED C08, C10, C11, C12, C13, C15, C16, C17, C19, C22; SCOPED (finite obligations of section 6.4) C01, C02, C03, C04, C05, C07, C09, C14, C18, C20, C21, C23; INHERITED C06, C24; NO_ADDITIONAL_GATE C25. This plan defines no new classification; matrix status is not satisfaction. These EQO ids are not inventory contract rows C01-C10. How the criteria show in this package:

- EQO-C07: gap plan lists every blocking prerequisite as blocking, none closed by this package.
- EQO-C10: each refinement record states affected domains and regression selection.
- EQO-C11: every result records the exact source SHA.
- EQO-C12: every exclusion or unrun item is listed with reason; only the Operator authorizes an exclusion.
- EQO-C13: a failure or missing item is recorded as such, never treated as accepted.
- EQO-C14: every failing item gets an owning package or disposition.
- EQO-C18: each residual finding names a proposed owner.
- EQO-C19: fresh-session `independent-quality-auditor` reproduction.
- EQO-C22: MP wins on conflict; conflicts are escalated.
- EQO-C23: refinement records reference existing qualification, no parallel one.
- Criteria not listed above keep their section 6.0.2 class. A REQUIRED criterion with no subject in this write set is reported as `no subject in this package` in the result; it is not reclassified.

## Sources

Inventory (unaccepted candidate) `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-01_INVENTORY.md` and `.csv`, cited by row id. DEC-xx are defined in `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (DEC-04 :315, DEC-05 :316, DEC-06 :317, DEC-13 :324, DEC-15 :326, DEC-18 :329, DEC-22 :333, DEC-27 :338, DEC-29 :340).

## Provider calls

Plan rule: zero live-provider calls, both before approval and during execution. No live infrastructure. Any need for a live call is an escalation.

## Flags and Operator decisions

- Operator decision (proposed assignment): MP:38 lists a refined consumer contract and a workload envelope as W1 outputs, while the II-W1-07 required outputs (MP:746) name neither. This plan proposes that II-W1-07 owns both.
- Resolved reading, to be confirmed at approval: "all 69 packages" (MP:730) means 69 disposition rows.
- FLAG AC attribution (DEC-27, master plan section 8 row `MP:3238`): the package block names final II-AC-01, but the II-AC-01 row lists only II-W0-01, II-W0-03, II-W0-04, II-W1-04 and II-W9-05. This package supplies inputs only and claims no II-AC-01 evidence.

## Code authorization

- Orchestrator decision 2026-12-05: code inside the write set of an Operator-approved plan is approved code; "No unapproved code changes" (MP:744) forbids code outside it. All code of this package stays under `tests/` and `testing_support/`; zero product code. Binding only through the Operator digest approval of this plan.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (force push;
merge or integration; gate opening; recording plan approval; push or PR other than once for the complete W1 package); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: A mandatory prerequisite is missing (authorized sequence or scope amendment); W4-07 depends on future W5-07 (split, MP:86); distributed infrastructure conflicts with the freeze; circular approval; any threshold edit after a failed trial; any needed edit of the master plan or register (separate approved ticket).

## Risk and rollback

Reopen only affected packages and reapprove the changed plan before delegation (MP:758).
