# ARCH-FREEZE execution contract alignment (technical plan, rev. 3, final targeted correction)

Status: **PLAN ONLY, nothing implemented.** Prepared 2026-12-05 in one session (no sub-sessions, no roadmap started).
Rev. 3 answers the independent review (verdict APPROVED_WITH_CORRECTIONS) findings F01-F08 only. It keeps the rev. 2
neutrality inventory N1-N14 and the domain quality outcomes Q1-Q6 (section B, unchanged except the N12/N14 targets).
It removes the rev. 2 runtime migration (Cursor route retirement), the global merge-commit mandate, the concurrency
expansion and the proposed `roadmap_contract_check.py`. It adds no product scope, roadmap, subsystem, policy layer,
scheduler, registry, dependency or orchestration mechanism. Sections C-J replace rev. 2 sections C-J.

## 0. Disposition of review findings

| ID | Disposition | Where |
|---|---|---|
| F01 | ACCEPTED. Three classes: (a) material Operator decisions (packet E, reserved list E.3), (b) deterministic milestone settlement by a pre-authorized independent role once the canonical predicate passes (E-2), (c) routine execution under the ticket contract. Full disposition of G2, R, FCS, M3, ENTRY, FRZ-FRZ, DS-ADM and every open OD item in E.2. Manual actions with reason and stage in section H | C, E, H |
| F02 | ACCEPTED. The #922 guard gets one stage-bound expected-red rule in C3 (E-3): a failing check passes only if check name and failing node IDs equal an entry derived from a `known_red_register.v1.json` row, read from the trusted base, bound to a terminating ladder rung. No entry, no pass. Publication path demonstrated by dry runs before G2, after G2 and after RB-2 (AT-P1..P3) | C, F |
| F03 | ACCEPTED. Explicit allow rule for the guarded route only; the existing `igx_bash_guard` hook checks the real hook-payload `session_id` against `--session` and the role eligibility in the authorization record; policy and guard blobs must equal `origin/development` (`TRUSTED_POLICY_PIN.yaml` from #922); `gh pr merge`, force push and push to `development` stay denied. Residual risk stated | C, D |
| F04 | ACCEPTED. Cursor Direct Execution route unchanged. Merge commit only for tickets named in the authorization record (evidence retention, Q1); squash unchanged elsewhere. No adapter parity required | C, E-5 |
| F05 | ACCEPTED. `roadmap_contract_check.py` removed. One bounded completeness and reachability check now, with existing validators and sources (AT-C1..C3); next task = native read of `WP12_DAG.md`, `rw_plan.v1.json`, RW_PLAN §9 and ACCOUNTING §1-4 | F, I |
| F06 | ACCEPTED. The authorization record is a delegation record in the existing format and folder, naming exact ticket IDs (no `NNN-*`, no ranges), each bound to its approved plan write set; recognized by `ticket_approval.record_names_ticket`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py`. Operator signs it; no self-signing or self-granting. Negative evidence AT-N1..N5 | C, F |
| F07 | ACCEPTED. Deploy-gate tests not blockers (PT-Q02 re-audit: green); #927 conditional (E.2); FINAL DELIVERY BASELINE / R1-R21 = supporting evidence; AF-0001..0007 reconciled (B.3); coverage is not reachability (AT-C2); L0 aggregate measured: 8177 / 8192 B, so no always-on edit; sequential, one active pytest | A, B.3, E |
| F08 | ACCEPTED. Recalculated without migration, checker and global policy; existing telemetry only; measured vs estimated separated; cap and stop conditions | J |

## A. Baseline (refreshed 2026-12-05)

| Item | Value |
|---|---|
| Audit baseline | `8b6a7745ab7aea934065e5b7f5a6447405d4587e` (ancestor of `origin/development`) |
| `origin/development` now | `7720933cb7de02871a7f2414e7239b79c64eb69c` (merge of PR #925, 2026-12-05 10:55 UTC) |
| Delta since rev. 2 | PR #925 (T-IGX-147-A, orchestrator handoff guard) **merged** despite audit FAIL (PR #935): `.claude` skills, `intergrax-core.md` (+5 lines), `CLAUDE.md`, `AGENTS.override.md`, `scripts/hooks/igx_orch_handoff_guard.py`, `igx_context_budget.py`. No overlap with this plan's write set except the L0 budget (below). Rev. 2 E-7 ("close #925 unmerged") is void |
| CI on `development` @7720933cb | `ticket-governance` failing, regression gate pending: the F02 deadlock is live, and this failure is not in any expected-red record, so it is a defect, not an exemption candidate (I.1) |
| PR #922 (T-IGX-145-A) | OPEN draft, head `b7ffb0c30`: `agent_merge.py` (C1-C8), `merge_policy/protected_paths.yaml`, `TRUSTED_POLICY_PIN.yaml`, `role_registry.yaml`, `igx_gov merge`; C3 rejects any non-green check; C7 squash only |
| PR #927 (`af-opb-last3b`) | OPEN draft, `8eca3a1b4`: OP-B 11/12; DELTA_OK on docs; 043-J amendment A2 CHANGES_REQUIRED, **unsigned**; FRZ-BND-06 open |
| GitHub `development` | no branch protection; ruleset `deletion` + `non_fast_forward` only; required checks not enforced |
| Runtimes | Claude Code: `gh pr merge`, force push, push to `development` denied. Cursor: guarded direct push (OD-AF-INT A), kept |
| L0 aggregate (`sync_agent_env.py` `L0_MAX_BYTES` 8192) | CLAUDE.md 1046 + AGENTS.md 2925 + core 3826 + english-only 380 = **8177 B**; headroom 15 B. Plan adds nothing to always-on files |
| FINAL DELIVERY BASELINE, R1-R21 | Operator accounting report from a prior ChatGPT session; supporting evidence only, not a queue (E-8) |

Preserved untouched: all worktrees; branches `af-opb-last3b`, `af-076a-partials`, `af-ptq02-reaudit`, `af-a4-051a`,
`af-a5-078d`; open PRs; SPEC/REPORT files; evidence, binding records, signed delegation records.

## B. Contradictions

Rev. 3 note: B.1 and B.2 are kept as found; remedies named in their last column are superseded by sections C-E where they differ.

### B.1 Execution contract (authority and integration)

| # | Contradiction | Source | Enforced by | Correction |
|---|---|---|---|---|
| B1 | Agent integration needed (C05), every merge human | `intergrax-core.md` Autonomy; `role_registry.yaml` orchestrator; ROADMAP_PLAN §0 | `.claude/settings.json` deny `gh pr merge`; nothing on GitHub | Canonical guarded route `igx_gov merge` (PR #922, amended); settings unchanged |
| B2 | #922 merges by squash | `agent_merge.py` C7; 145-A D-2 | proposal | Squash breaks evidence reachability (MEP:578, :750 item 14, R2/R5). Canonical merge method becomes **merge commit for all PRs** (not an ARCH-FREEZE exception) |
| B3 | Two integration contracts by runtime | Cursor direct push (A, "Runtime split"); Claude Code PR-only | Cursor hooks vs Claude settings | One contract for every runtime: PR + guarded merge. Cursor direct push to `development` retired; integrator role runtime-neutral (E-12) |
| B4 | Integration reserved to Operator / D-3 unsigned | packet P-5; register OD-AF-21a (:49), OD-AF-CLOSE-D3 (:99, :121, :142) | role_registry pin | Superseded by E-2 in the canonical decision register |
| B5 | Delegation records: "Merge stays human" (AF_STANDING :15), RW_TRAIN S4 | signed records | process | Records unchanged; merge right granted separately by E-2 (authorization class) |
| B6 | Delegation series do not cover all remaining tickets; RW_TRAIN record unsigned | AF_STANDING (043, 046, 051, 052, 053, 065, 078, 115) | `verify_plan_approval.py` | E-3 extends series in a new authorization record |
| B7 | Auditor START per stage by Operator | MEP:554, packet P-6 | process | E-4 grants START at stage gate (authorization record) |
| B8 | Correction limit differs | `igx-autonomy`: one correction per worker per step; mandate C09: at most two per cause | none | Canonical `igx-autonomy` = two ineffective attempts per cause, then ESCALATION |
| B9 | Plan approval and lifecycle signatures | `plan_approvers.yaml`, `task_lifecycle.yaml` | validators | Unchanged; signed per ticket under E-3 |
| B10 | GitHub enforces nothing | repo settings | none | E-5 (human): merge commits only; required checks; no bypass |
| B11 | Merge guard C5 needs merger ≠ implementer/reviewer session | `agent_merge.py` C4/C5 | guard | Unchanged; canonical role separation already says so |
| B12 | #925 adds threshold handoff | PR #925 | not merged | Not adopted (C09); E-7 |

### B.2 Neutrality inventory (procedural rules inside ARCH-FREEZE documents)

Method: 197 ARCH-FREEZE files scanned for procedural terms (models, sessions, worktrees, push/merge/PR mechanics,
concurrency, handoff, SPEC/REPORT, tokens). Hits in evidence, logs, historical handoffs and binding records are
records, not rules, and stay unchanged. Normative documents with procedural rules:

| # | Location | Rule (class) | Product/quality requirement kept | Canonical source of the procedure |
|---|---|---|---|---|
| N1 | MEP §K (l.531-590) | orchestrator role, dashboard, session types with **models (Sonnet/Opus)**, one sub-session per step, ≤ 6 live sessions, ≤ 5 implementers, file-overlap serialization (procedure) | none (dashboard "not evidence" already) | `role_registry.yaml`, `intergrax-core.md`, `PARALLEL-EXECUTION.md`, `igx-autonomy` |
| N2 | MEP §I l.492 | one pytest across all sessions, lock path (procedure; contradicts core 10-slot rule) | certifying runs reproducible at the pinned SHA (Q4) | `intergrax-core.md` Test budget |
| N3 | MEP §K l.577-585 | merge-commit rule "the orchestrator enforces"; `verify_plan_approval` before a sub-session starts (procedure) | Q1 evidence reachability | `merge_policy` + `agent_merge.py`; `task_lifecycle.yaml` |
| N4 | MEP §L l.554, 610-622 | auditor sessions started on Operator confirmation, model, handoff-record fields (procedure + authority) | Q2 independence of verifier/auditor/certifier from every implementer | `INDEPENDENT-REVIEW-HANDOFF.md`, `intergrax-independent-audit`, IIAC verifiers; START authority → authorization record |
| N5 | MEP §M (l.633-692), OD-AF-02 l.667 | Operator decision package; "execution authority: orchestrator starts sub-sessions, branches" (authority) | list of certification decisions as required outcomes (G2, FCS, M3, ENTRY, FRZ-FRZ…) | `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (authorization) |
| N6 | MEP §O (l.734-765) | STOP/recovery procedure mixed with invalidating conditions | invalidating conditions restated as outcomes (e.g. item 14 → "an evidence SHA not reachable from `development` invalidates the pin") | `igx-autonomy` ESCALATION types |
| N7 | MEP §P (l.766-801) | orchestrator operating instruction, loop, task contract (procedure) | task contract fields that are product (scope, acceptance, evidence) move to the standard's task card | `igx-autonomy`, `intergrax-core.md`, ROADMAP_DESIGN_STANDARD |
| N8 | MEP V6.1 | train/history mechanics | W3 lands on `development`; history preserved (Q1) | `merge_policy` |
| N9 | ROADMAP_PLAN rev. 5 §0, §3, §4, launch cards L-01..L-07, ledger-writer rule, P-packet | integration ban, 2 writers / 6 sessions / pytest lock, session prompts, Operator packet (procedure + authority) | stages S0-S9 → node IDs, dependencies, acceptance pointers | core, `PARALLEL-EXECUTION.md`, authorization record |
| N10 | `ARCH_FREEZE_ORCHESTRATOR_HANDOFF.md` | model (Sonnet), session IDs, signing steps, context target, sub-session rules | none | canonical env; file marked historical |
| N11 | `ARCH_FREEZE_OPERATOR_PACKET.md` | open authorization items | none | decision register (E list) |
| N12 | ACCOUNTING §5 "two implementers at most while budget WARNING"; "serial on `*_wiring.py`" lanes | concurrency (procedure) | real content dependencies are already RW_PLAN §9 edges | authorization record: one implementer, one active pytest for this mandate (rev. 3) |
| N13 | `coordination/arch-freeze/0001..0007` | SDD SPEC/REPORT as delivery route for 076-A (executor-specific) | 076-A scope and acceptance stay in `PLAN_T-IGX-076-A` | none (SDD off path, E-6); artifacts kept as history |
| N14 | `igx-enterprise-delivery.md:14-15`, `role_registry.yaml` integrator `runtime: cursor`, Cursor push hooks | runtime-specific rights (environment, not roadmap) | — | unchanged: Cursor route stays an adapter of the one authorization contract (rev. 3, F04; E-12 withdrawn) |

Kept as product/domain (no change): RW_PLAN §9 edges ("merges before" = lands on `development` before; holds for any
executor); MEP §C-H, J (nodes, ladder), N (closure matrix N1-N13), V5.1-V5.4 (pins, red-first evidence, prefix recovery,
no waiver), V6.2-V6.3 (ladder, held-path freeze); FRZ matrix (225); coverage matrix; KNOWN_RED_REGISTER.
Domain quality requirements extracted as outcomes: **Q1** evidence SHAs stay ancestors of `development`; **Q2**
independence of verification, audit and certification; **Q3** red-first evidence, non-reproducible RED → Operator case,
never RED_AT_PREFIX; **Q4** certifying runs reproducible at the pinned SHA; **Q5** ladder G2 → R → FCS → M3 → ENTRY → CLOSED,
held paths frozen from G2, no product change after FCS; **Q6** one consolidated verification at one SHA; FRZ PASS only at M3.
None needs a domain exception from the canonical procedure, so no exception is proposed.


### B.3 Reconciliation (F07)

| Item | State found | Disposition (deterministic, ticket route; no SDD) |
|---|---|---|
| AF-0001 | REPORT COMPLETE | none |
| AF-0002 | PARTIAL: mandatory separate verification missing | independent V on the 076-A ticket route, in the consolidated verification (Q6) |
| AF-0003 | COMPLETE, conditional on verified publication of its REPORT | publication check: REPORT tracked and reachable from `origin/development`; else publish with the 076-A PR |
| AF-0004 | REPORT names product candidate `6910686ce902a2b76253cec1eeffd226a4ebc3f6`; not independently verified | ancestry check against `development`, then V like 0002 |
| AF-0005..0007 | PARTIAL | remainder implemented on 076-A (ACCOUNTING §3), then V |
| 4 deploy-gate tests | green per latest PT-Q02 re-audit | not blockers; reopen only on new red evidence |
| PR #927 | unsigned 043-J amendment A2 (CHANGES_REQUIRED) | E-8 item (a) |
| 218-ID coverage | coverage of IDs only | reachability proven separately by AT-C2 |
| Concurrency | rev. 2 E-13 | withdrawn; one implementer at a time, one active pytest, in the authorization record |

Decision classes: **approved and signed** (PDC-D6-R024 variant A; corrected EX-D6-05 wording; standing signing delegation
`AF_STANDING_SIGNING_DELEGATION_RECORD.md@73e60377`; OD-AF-20/21 standing PR rules; OD-AF-INT A Cursor route);
**previously recorded** (rows in `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`, reused, not re-decided); **open material**
(packet E.1 and reserved list E.3); **deterministic actions** (everything else: ticket route, guard, settlement predicates).

## C. Revised minimal write set (two PRs; the Operator merges both by hand, once)

**PR-1: PR #922 amended (T-IGX-145-A; protected surfaces).** Only these deltas on top of #922:

| File | Change | Finding |
|---|---|---|
| `scripts/governance/agent_merge.py` | C3: a non-green check passes only through E-15 (entry match on check name and failing node IDs, stage live per `ARCH_FREEZE_SHA_LADDER.md`, both read from `origin/development`); any other non-green or pending check refuses. C7: `--merge --match-head-commit` when the PR's `Ref:` ticket is named in the authorization record, squash unchanged otherwise. Refuse when the PR ticket is not named in the record while the record is the active mandate | F02, F04, F06 |
| `governance/merge_policy/protected_paths.yaml` (from #922) | add `expected_red:` list (initially only entries named in E-15) | F02 |
| `governance/TRUSTED_POLICY_PIN.yaml` (from #922) | pin covers merge policy and `agent_merge.py`; guard refuses when the working copy blob differs from `origin/development` | F03 |
| `scripts/hooks/igx_bash_guard.py` | for `igx_gov merge`: deny unless `--session` equals the hook payload `session_id` and that session is not implementer or reviewer of the ticket | F03 |
| `.claude/settings.json` | allow `Bash(uv run python -m scripts.governance.igx_gov merge *)` and the PowerShell twin; all denials kept | F03 |
| regression workflow (existing, only if it does not already publish JUnit) | upload the existing pytest `--junitxml` as an artifact so the guard reads failing node IDs from CI, not from the caller | F02 |
| `tests/unit/governance/test_agent_merge_guard.py`, `test_claude_surface_unchanged.py`, the existing `igx_bash_guard` test | cases AT-E*, AT-N* | all |

Not changed (rev. 2 items withdrawn): Cursor guard and push scripts, `role_registry.yaml` beyond #922, `igx-enterprise-delivery`,
`intergrax-core.md`, `igx-autonomy`, `coordination/README.md`, DevOS README, any global merge method, any checker.

**PR-2: documentation and authorization (no code).**

| File | Change | Finding |
|---|---|---|
| `arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md` (new record, existing delegation-record format) | exact ticket IDs (E-3) each bound to its approved plan write set; action classes; settlement role (E-14); expected-red entries (E-15); one implementer, one active pytest; budget (E-9); reserved list (E.3); Operator signature | F01, F06 |
| `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | rows for E-1..E-15 as decided; E-12, E-13 recorded as withdrawn | F07 |
| `MEP-AF2_v2.1.md` + `SOURCES.sha256` | Appendix V7: N1-N8 are procedure, superseded by their canonical sources; Q1-Q6 kept as requirements; re-pin | neutrality |
| `ARCH_FREEZE_ROADMAP_PLAN.md`, `ARCH_FREEZE_ORCHESTRATOR_HANDOFF.md`, `ARCH_FREEZE_OPERATOR_PACKET.md`, `ARCH_FREEZE_ACCOUNTING_2026-12-05.md` | procedural lines N9-N12 replaced by one pointer line each; handoff and packet headed "historical" | neutrality |
| `governance/POLICY-HIERARCHY.md` | one section: product / authorization / procedure source classes; roadmaps carry the product class only (E-11) | neutrality |

## D. Guarded publication path (F02, F03)

Route: `uv run python -m scripts.governance.igx_gov merge --pr N --expect-sha S --session <own id>`, run by a merger
session named eligible in the record. Checks in order: hook (session identity from payload, role eligibility) → guard
from trusted blob → C1 ticket approval (existing validators) → C2 head = S, pinned → C3 green or E-15 match → C4 review
PASS bound to S → C5 merger ≠ implementer, reviewer → C6 not draft, clean → C7 method → C8 protected paths exit 3.
Stage behaviour: before G2, entries derived from register rows of any class may be live until their bound rung; after
R (RB-2 PASS) only ENV and OUT entries remain live; at M3 the register M3 rule applies (red set = proven ENV + OUT,
FIX and UNKNOWN fail). A check that is not a pytest job (e.g. `ticket-governance`) can never be expected-red.
Residual risk, stated: local hooks and settings live in the checkout a local agent can edit; the authoritative
controls are the head-pinned merge, trusted-blob comparison and the server ruleset (E-5). Reviewer identity stays
process-attested (session id in the review record), not cryptographic.

## E. Consolidated Operator decision packet (one authorization; rev. 2 numbering kept)

### E.1 Decisions (exact texts)

| ID | Review | Exact decision text | Rec. |
|---|---|---|---|
| E-1 | revised | "I approve `AF_EXECUTION_AUTHORIZATION_RECORD.md` at the commit named in my signature as the only grant for ARCH-FREEZE execution. It authorizes only the tickets it names, only within each ticket's approved plan write set, by the canonical execution contract (role registry, task lifecycle, ticket approval grammar, guarded merge route). It grants no authority over other roadmaps, protected surfaces, GitHub settings, environment or vendors, and no one may extend it." | APPROVE |
| E-2 | revised | "The guarded merge route of PR #922 as amended in this plan rev. 3 is approved for tickets named in the record; direct `gh pr merge`, force push and push to `development` stay denied for Claude Code." | APPROVE |
| E-3 | revised | "The record names these tickets exactly: T-IGX-043-A, -B, -C, -D, -E, -F, -G, -H, -I, -J, -M, -N; T-IGX-046-D, -G; T-IGX-051-A, -B, -C, -D, -E, -F, -G, -H, -I, -N; T-IGX-052-C, -I, -J; T-IGX-050-H; T-IGX-078-C, -D, -E; T-IGX-076-A; T-IGX-077-A, -B, -C; T-IGX-080-A; T-IGX-115-B, -J; T-IGX-039-A; plus the documentation and test node tickets listed in record annex A, fixed by check AT-C2 before I sign. T-IGX-044-F stays excluded. A write-set amendment needs a new independent review and delegate signature; a row with no owning ticket returns to me." | APPROVE |
| E-4 | accepted | "Independent auditor sessions for PT-AUD-ENF1, PT-AUD-ENF12, PT-Q02, ECAP-2C, PT-VBN, RB-2 and W8-INDEP-CONFIRM may start when their predecessors in `WP12_DAG.md` have landed. An auditor authored, implemented, reviewed and merged nothing it audits." | APPROVE |
| E-5 | revised | "GitHub `development`: I add a ruleset with required status checks (the checks that must be green at the current stage; an expected-red check joins the list when its entry ends) and no bypass. Merge methods stay enabled; merge commit is enforced by the guard only for tickets in the record." | APPROVE (you act) |
| E-6 | accepted | "SDD is off the ARCH-FREEZE path: no new SPEC or enrollment; the 076-A remainder and the verification of AF-0002, 0004-0007 run on the ticket route; nothing is deleted." | APPROVE |
| E-7 | revised | "PR #925 is merged and is not part of ARCH-FREEZE; its audit FAIL is handled outside this plan." | NOTE |
| E-8 | revised | "(a) PR #927 merges only after the 043-J amendment A2 is re-planned, independently reviewed PASS, delegate-signed and the guard passes; FRZ-BND-06 stays open until then. (b) 043-F and CFG-08 plan approvals go through the delegate signer under the record. (c) The four strict capability-graph failures are fixed inside 051-I. (d) 051-G counts and 078-C type counts with Q-WF-04 are taken at the pin. (e) 051-N questions use the draft defaults." | APPROVE |
| E-9 | revised | "Budget: correction cap USD 65; ARCH-FREEZE execution cap per wave as I write it in the record; work stops at 100 % of a cap and at the stop conditions in plan section J." | APPROVE (amounts yours) |
| E-10 | revised | "FINAL DELIVERY BASELINE and R1-R21 are supporting evidence. The only queue is `WP12_DAG.md` / `rw_plan.v1.json` with RW_PLAN §9 edges and ACCOUNTING §1-4 items." | APPROVE |
| E-11 | accepted | "Roadmaps carry product scope, requirements, dependencies, acceptance and quality only; procedure lives in its canonical environment source, authority in authorization records. Other roadmaps are corrected at their next revision, not now." | APPROVE |
| E-12 | rejected | withdrawn: Cursor route not retired | — |
| E-13 | rejected | withdrawn: no concurrency change | — |
| E-14 | new (F01) | "G2, R (on RB-2 / OD-AF-12 PASS), FCS, M3 (OD-AF-14), FRZ-FRZ and CLOSED are settled by a fresh session independent of the evidence (not author, implementer, reviewer, merger or orchestrator of it) when the canonical predicate in `ARCH_FREEZE_SHA_LADDER.md` / MEP §J passes at the named SHA; the settlement records the SHA and predicate outputs. A failing predicate, a waiver need or a non-reproducible RED comes to me. ENTRY and DS-ADM stay mine." | APPROVE |
| E-15 | new (F02) | "A failing required check may pass the guard only when its check name and failing node IDs equal an entry in the merge policy at `origin/development`, each entry derived from a `known_red_register.v1.json` row and bound to an ending rung (FIX/UNKNOWN: R; ENV/OUT: M3 rule). Initial entries: those listed in the record, derived by AT-C1. No other exemption exists." | APPROVE |

### E.2 Milestone and OD disposition

| Item | Class |
|---|---|
| G2, R, FCS, M3, FRZ-FRZ, CLOSED, RB-2 / OD-AF-12, OD-AF-14 | deterministic settlement (E-14) |
| ENTRY, DS-ADM | Operator (production admission) |
| OD-AF-15, OD-AF-16b (B7/B8 baseline promotion), OD-ARCH-FREEZE-01 | Operator (authority over baselines; not reduced to a predicate) |
| OD-AF-23 / Q-SEAM-05 (DEBT-03, 051-H) | Operator (material, pending signature) |
| WP12 Q15 (DP-60), 044-F digests | Operator |
| PT-S01..S04 rulesets, 115-B held-path check required, E-5 | Operator (GitHub settings) |
| 043-F, CFG-08, 051-I, 051-G, 078-C / Q-WF-04, 051-N | E-8 (b)-(e) |
| PDC-D6-R024, EX-D6-05 | approved earlier; no action |

### E.3 Reserved (never delegated)
Scope change, waiver or security exception, production admission, budget increase, protected authority or protected
path changes, GitHub settings, environment or vendor changes (C10/C15), each non-reproducible historical RED.

## F. Tests and targeted acceptance evidence

Existing, run once per PR (one active pytest): `test_agent_merge_guard.py`, `test_claude_surface_unchanged.py`, the
`igx_bash_guard` and `ticket_approval` / `verify_plan_approval` tests, `sync_agent_env.py --check` (L0 ≤ 8192 B),
`verify_arch_freeze_plan_traceability.py` (MEP re-pin), `igx_gov ticket`.

| ID | Evidence |
|---|---|
| AT-E1..E5 | guard unit: entry match passes; extra failing node refuses; entry past its rung refuses; non-pytest check refuses; entry only in candidate (not base) refuses |
| AT-N1 | ticket not named in record → `unresolvable_delegation_reference` |
| AT-N2 | PR `Ref:` of another roadmap (e.g. T-IGX-098-A) → guard refuses |
| AT-N3 | PR touching a protected path → exit 3 |
| AT-N4 | `--session` ≠ payload `session_id`, or merger = implementer/reviewer → hook deny / C5 refuse |
| AT-N5 | `gh pr merge`, force push, push to `development` → denied; guard or policy blob ≠ `origin/development` → refuse |
| AT-C1 | expected-red entries derived from register rows (node IDs, class, rung); `ticket-governance` red on 7720933cb classified as defect |
| AT-C2 | one-time completeness and reachability, existing tools only: `build_rw_plan.py` topological order acyclic; every ACCOUNTING §1-4 item and `rw_plan.v1.json` node has an owning ticket in E-3 or a listed Operator item; each ticket's predecessors are landed or in E-3; output fixes record annex A |
| AT-C3 | `verify_rw_plan_phase_check3.py`, traceability verifier green at the PR-2 head |
| AT-P1..P3 | guard dry runs (no merge): #927 before G2; first PR after G2; first PR after R. Expected outcome recorded beforehand |

## G. Rollback
PR-1 and PR-2 revert by one revert commit each (Operator). The record is voided by an Operator register row. No data
migration, no settings outside the two allow lines.

## H. Remaining unavoidable manual actions

| Action | Reason | Stage |
|---|---|---|
| Sign E-1..E-15 and the record | authority | before launch |
| Merge PR-1 and PR-2 | protected surfaces | before launch |
| Ruleset E-5, PT-S01..S04, 115-B required | GitHub settings | E-5 before launch; others at G2 |
| ENTRY, DS-ADM | production admission | after M3 |
| OD-AF-15, OD-AF-16b, OD-ARCH-FREEZE-01, OD-AF-23, WP12 Q15, 044-F | material Operator items | at their WP12 node |
| Non-reproducible RED, waiver, scope or budget change | reserved | when raised (ESCALATION) |
| Environment or vendor change (C10/C15) | operator freeze | only if new red evidence |

## I. Final roadmap launch instruction
I.1 Preconditions: PR-1, PR-2 merged; record signed; E-5 ruleset set; `ticket-governance` on `development` green
(fixed under T-IGX-145-A or a CI hotfix ticket, never exempted).
I.2 One message to one fresh session in `D:\Projekty\intergrax`, any model the Operator selects:
"Execute ARCH-FREEZE under `AF_EXECUTION_AUTHORIZATION_RECORD.md`. Select the next task by reading `WP12_DAG.md`,
`rw_plan.v1.json`, RW_PLAN §9 and ACCOUNTING §1-4: the first node whose predecessors have landed and whose ticket the
record names. Follow the canonical contract for roles, approval, review, merge and settlement; one implementer at a
time, one active pytest. Stop on ESCALATION types, a reserved item, a cap or the stop conditions."

## J. Cost

| | USD |
|---|---|
| Measured so far | not read: no existing telemetry export for this planning session; read at launch from `uv run python -m scripts.governance.token_budget` and app usage |
| PR-1 amendment, implement + tests | 12-22 (estimate) |
| PR-1 independent review | 4-7 |
| PR-2 docs + record + AT-C1/C2 | 8-15 |
| PR-2 independent review | 3-6 |
| AT-P1..P3 dry runs | 2-4 |
| **Total** | **29-54, cap 65** |

Stop conditions: 100 % of a cap; two ineffective attempts at the same step; any reserved item; any check outside E-15
failing; a guard result that contradicts the recorded expectation in AT-P1..P3. ARCH-FREEZE execution itself is
budgeted per wave in the record (E-9), measured with the same existing telemetry.
