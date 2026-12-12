# PLAN T-IGX-152-B | Package B: ARCH-FREEZE neutrality and execution authorization record (docs only)

## Purpose

Make the ARCH-FREEZE documents procedure-neutral (product scope, requirements, dependencies, acceptance and quality
only) and give ARCH-FREEZE execution one Operator-signed authorization record in the existing delegation-record
format. No code, no new grammar, subsystem, checker, scheduler, registry, policy layer or dispatcher.

## Dependency

Implementation starts only after T-IGX-152-A is merged (the record relies on its guarded merge, default-deny
allowlist and expected-red rule). Baseline facts: `PLAN_T-IGX-152-A.md` section Baseline.

## Write set (exact; all exist at `0dfd6bb37` unless marked new)

1. `docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md` (new)
2. `docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`
3. `docs/project/maintainers/qualification/arch_freeze_program/MEP-AF2_v2.1.md`
4. `docs/project/maintainers/qualification/arch_freeze_program/SOURCES.sha256` (re-pin of file 3; new pin line for
   file 1, as the folder pins `DELEGATION_RECORD_*` and `RW_TRAIN_*` records (not
   `AF_STANDING_SIGNING_DELEGATION_RECORD.md`); computed on the signed text at the final head. Order: the Operator
   commits the signature; then the T-IGX-152-B Implementer session adds the file-1 pin line in one follow-up commit
   on the same PR and runs B03; then the Operator merges. If the Operator prefers to sign last, the Operator adds the
   pin line in the signing commit instead)
5. `agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md`
6. `agent-env/plans/ARCH_FREEZE_ORCHESTRATOR_HANDOFF.md`
7. `agent-env/plans/ARCH_FREEZE_OPERATOR_PACKET.md`
8. `agent-env/plans/ARCH_FREEZE_ACCOUNTING_2026-12-05.md`
9. `governance/tickets/T-IGX-152-B.md`, `governance/tickets/plans/PLAN_T-IGX-152-B.md`

`governance/POLICY-HIERARCHY.md` (rev. 3 PR-2) moved to T-IGX-152-A. Files 1-2 are authorization documents: never
agent-mergeable; the Operator merges this PR.

## Neutrality disposition N1-N14

| # | Location | Disposition |
|---|---|---|
| N1 | MEP §K (models, session counts, dashboard) | MEP Appendix V7: procedure, superseded by `role_registry.yaml`, core, `PARALLEL-EXECUTION.md`, `igx-autonomy` |
| N2 | MEP §I pytest lock | V7: superseded by core Test budget; Q4 kept |
| N3 | MEP §K merge-commit rule, plan check before sub-session | V7: superseded by merge policy + `agent_merge.py` C7, `task_lifecycle.yaml`; Q1 kept |
| N4 | MEP §L auditor start, model, handoff fields | V7: procedure to `INDEPENDENT-REVIEW-HANDOFF.md`; START authority in the record (E-4); Q2 kept |
| N5 | MEP §M execution authority | V7: authority in the decision register and record; decision list kept as outcomes |
| N6 | MEP §O STOP/recovery | V7: invalidating conditions restated as outcomes; recovery to `igx-autonomy` |
| N7 | MEP §P orchestrator loop, task contract | V7: procedure superseded; product task-card fields kept |
| N8 | MEP V6.1 train mechanics | V7: superseded by merge policy; Q1 kept |
| N9 | ROADMAP_PLAN §0, §3, §4, L-01..L-07, P-packet | procedural lines replaced by one pointer line; stages, nodes, edges, acceptance kept |
| N10 | ORCHESTRATOR_HANDOFF | headed "historical"; one pointer line |
| N11 | OPERATOR_PACKET | headed "historical"; open items point to the register |
| N12 | ACCOUNTING §5 concurrency lanes | one pointer line to the record (one implementer, one active pytest) |
| N13 | `coordination/arch-freeze/0001..0007` | unchanged, history; SDD off path (E-6) |
| N14 | Cursor runtime rights | unchanged; Cursor route is an adapter of the one contract |

Preserved: Q1-Q6 (MEP V7 restates them verbatim from rev. 3 B.2); MEP §C-H, J, N, V5.1-V5.4, V6.2-V6.3; RW_PLAN §9
edges; the 225-row FRZ matrix and counters 225/26; KNOWN_RED_REGISTER. No product requirement is removed.

## Authorization record (file 1)

Existing delegation-record format and folder (as `AF_STANDING_SIGNING_DELEGATION_RECORD.md`), recognised by
`ticket_approval.record_names_ticket`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py`. Content: exact ticket
IDs of E-3 plus annex A, by ID only (no `NNN-*`, no ranges); the record restates no write set: each ticket's own
delegate-approved plan digest governs its write set. Further: action classes; settlement roles (section Rungs);
expected-red note (E-15; entries live only in the merge policy); one implementer and one active pytest; budget (E-9);
reserved list (rev. 3 E.3); Operator signature. No self-signing, no self-granting, not extendable by agents.
A ticket counts as named when the record's commit is an ancestor of `origin/development` and the record file at that
commit names it (`record_names_ticket`). That function matches any `T-IGX-NNN-X` token anywhere in the file (no word
boundary), plus `T-IGX-NNN-X..Y` and `T-IGX-NNN-*`. Therefore the record writes the full `T-IGX-` form only for
authorized tickets. Every other ticket (excluded, predecessor, reserved, this package's own tickets unless authorized)
is written in the short form without the prefix, e.g. `044-F (excluded)`, which the regex does not match (verified at
`0dfd6bb37`: `044-F`, `IGX-044-F`, `t-igx-044-f` do not match); no ticket file paths of unauthorized tickets. No new
grammar. B03 checks this by a grep: every `T-IGX-` token in the record is in the authorized list.

Scope limit: ARCH-FREEZE CLOSED is not production admission of real integrations. Real vendor or provider
integrations stay under their own admission (C10/C15 freeze, `/intergrax-env-vendor-qualification`,
`docs/project/architecture/satellites/PLATFORM_PLUGINS_provider_qualification.md`); the record and MEP V7 say so.

## E-1..E-15 re-disposition under this contract (register rows, file 2)

| ID | Disposition |
|---|---|
| E-1 | APPROVE as rev. 3 text; the record is the only ARCH-FREEZE grant |
| E-2 | guarded merge route of #922 as amended by T-IGX-152-A for tickets named in the record; merge commit only for those tickets; `gh pr merge`, force push, push to `development` stay denied for Claude Code. The register's "D-3 orchestrator merge-only override" (AF-CLOSE OP-A item 3, with AD-AF-DEVTRAIN; MEP Appendix V6 section K row) is marked SUPERSEDED: it conflicts with `orchestrator` `may_commit: false` and with merge through `igx_gov merge` only; AD-AF-DEVTRAIN (development-as-train ladder) itself stays DECIDED |
| E-3 | ticket list as rev. 3, plus annex A fixed by AT-C2; T-IGX-044-F excluded; 043-J executable only per E-8(a) |
| E-4 | APPROVE as rev. 3 text |
| E-5 | Operator ruleset with required checks = `required_checks` of the merge policy, no bypass (PLAN A); merge methods stay enabled |
| E-6 | APPROVE: SDD off path; no SPEC, no enrollment |
| E-7 | NOTE: #925 merged, not part of ARCH-FREEZE; its audit FAIL handled outside this plan |
| E-8(a) | #927 merged (`3e938fff3`) with an unsigned A2 (CHANGES_REQUIRED). T-IGX-043-J ticket `Plan digest: cd6f4d97...`; `verify_plan_approval.py` at `0dfd6bb37` reports current `85a75762...` (the approval package cited `a090ddd2...`, which is the previously signed digest line): approval stale either way. No revert, no acceptance. Before any 043-J work: A2 re-plan, independent review PASS, delegate signature. FRZ-BND-06 stays open; TYP-05/DEBT-04 red-first logs kept as evidence, not settled |
| E-8(b)-(e) | as rev. 3 text |
| E-9 | APPROVE; amounts written by the Operator |
| E-10 | FINAL DELIVERY BASELINE and R1-R21 supporting evidence only; the queue is `WP12_DAG.md` / `rw_plan.v1.json`, RW_PLAN §9, ACCOUNTING §1-4 |
| E-11 | APPROVE; other roadmaps corrected at their next revision |
| E-12, E-13 | withdrawn (Cursor route kept; no concurrency change) |
| E-14 | APPROVE; rungs settled per section Rungs (predicate first, then the named settling role) |
| E-15 | APPROVE with initial `expected_red: []`; an entry (with stage, rung, `expires`) is added only by an Operator change of the merge policy and the ruleset, in the order of PLAN A |

Rev. 3 I.1 corrected: the red `ticket-governance` run is PR #866 (`development` -> `main`, 54 legacy tickets), not
`development`. Launch precondition becomes: required checks green on the `development` head at launch.

## Operator items kept (meanings verified from sources)

- ENTRY: `T-B7-COORD-ARCH-FRZ` (MEP-AF2 §J); ladder G2 -> R -> FCS -> M3 -> ENTRY -> FRZ-FRZ -> CLOSED.
- DS-ADM: ARCH-FREEZE admission operator steps (register row DS-ADM; prerequisite ENTRY).
- OD-ARCH-FREEZE-01: ARCH-FREEZE admission (§15), decided inside DS-ADM; OPEN.
- OD-AF-15: closure text and acceptance of the FRZ promotions; OPEN.
- OD-AF-16b: post-freeze baseline promotion and the §16 handoff (`T-AF2-POST-BASELINE`); OPEN.
All five stay Operator; none is reduced to a predicate.

## Reconciliation AF-0001..0007 (rev. 3 B.3)

AF-0001 none; AF-0002 independent verification on the 076-A ticket route; AF-0003 publication check (REPORT tracked
and reachable from `origin/development`, else published with the 076-A PR); AF-0004 ancestry check of
`6910686ce902a2b76253cec1eeffd226a4ebc3f6`, then verification; AF-0005..0007 remainder on 076-A, then verification.
FINAL DELIVERY BASELINE and R1-R21: supporting evidence only, not a queue.

## Rungs and settlement (E-14)

Predicates are not restated here; sources: `ARCH_FREEZE_SHA_LADDER.md`, MEP-AF2 v2.1 Appendix V6 and §N,
`ARCH_FREEZE_ROADMAP_PLAN.md` S3-S9. The settling role is never the implementer of the work being settled.

| Rung | Stage | Class | Predicate source | Settling role |
|---|---|---|---|---|
| G2 | W3 end (S3) | deterministic predicate | MEP V6 / ladder row G2: `development` commit after the last product change | independent auditor (PT-Q02, S4.1) confirms; held-path list activation at G2 (T-IGX-115-B, FRZ-FRZ-10) = Operator item, as in PLAN A |
| R | W4 (S4.4) | routine execution | ladder row R: RB-2 phase-2 docs commit, `git diff G2 R` docs only | RB-2 certifier session (S4.3) |
| FCS | W4 (S4.5) | Operator decision | ladder row FCS: held paths equal G2; `verify_iiac_policy_activation.py --require-in-force` exit 0 | Operator |
| M3 | W6 (S6.4-S6.5) | Operator decision | ladder row M3: EBH-7 final pin, product tree equal G2, independent B6 | Operator (OD-AF-14) |
| FRZ-FRZ | W8 (S8) | Operator decision | T-B7-FRZ-FRZ §15 dossier, auditor #4 (T-AF2-W8-INDEP-CONFIRM) | Operator (DS-ADM / OD-ARCH-FREEZE-01) |
| CLOSED | S9 | Operator decision | MEP §N exact-SHA closure matrix, N1-N13 terminal check | Operator (OD-AF-15 closure text) |

## Annex A completeness (AT-C2, existing tools only)

Inputs: `arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`, `WP12_DAG.md`, `rw_plan.v1.json`, RW_PLAN §9, ACCOUNTING
§1-4. Annex A row = ticket ID | stage (W0..W8) | predecessors (ledger nodes, or ticket IDs: full `T-IGX-` form only for
authorized tickets, short form such as `044-F` for all others, per section Authorization record) | evidence pointer (ledger
row or DAG node).

1. `uv run python scripts/governance/build_rw_plan.py` then `git diff --exit-code` on the generated `rw_plan`
   files (generator fails closed; topological order acyclic; regeneration yields no diff).
2. `uv run python scripts/governance/verify_rw_plan_phase_check3.py`.
3. `uv run python scripts/governance/verify_arch_freeze_plan_traceability.py` (MEP re-pin).
Every ledger row not `DONE-FORMAL`/`VOID`, ACCOUNTING §1-4 item and `rw_plan.v1.json` node has an owning ticket in E-3/annex A or a listed Operator item;
each ticket's predecessors are landed or named. A row without an owning ticket returns to the Operator.

## Acceptance (Operator)

| ID | Check |
|---|---|
| B01 | MEP V7 and pointer lines replace N1-N12 procedure only; Q1-Q6 and 225 FRZ rows unchanged (diff review) |
| B02 | AT-C2 commands exit 0; annex A lists exact IDs, each with stage, predecessors and evidence pointer; ledger rows covered |
| B03 | record validates with `verify_plan_approval.py` for one named ticket and refuses an unnamed one and an excluded one (044-F, written short form); every `T-IGX-` token in the record is an authorized ID; `sha256sum -c SOURCES.sha256` passes with the file-1 line; record and MEP V7 carry the scope limit |
| B04 | register rows E-1..E-15 match the table above, E-12/E-13 withdrawn, E-8(a) as stated, D-3 override SUPERSEDED |
| B05 | Operator signs the record and merges the PR |

## Verification commands

1. The three AT-C2 commands above.
2. `uv run python -m scripts.governance.igx_gov ticket`

## Rollback

One revert commit (Operator); the record is voided by an Operator register row.

## Out of scope

Code, tests, settings, hooks, merge policy (T-IGX-152-A); other roadmaps; SDD artefacts; GitHub settings; any
decision reserved in rev. 3 E.3.
