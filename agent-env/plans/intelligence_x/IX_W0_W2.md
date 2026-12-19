# INTELLIGENCE-X W0-W2 (docs and as-built baseline, first vertical slice) — launch-ready package plans

Status: DRAFT orchestration aid; MP wins on conflict. Approves nothing, opens no gate, adds no scope beyond MP. Date 2026-12-04. Planning only; no ticket or product file is created or edited by this file.

## 0. Conventions used by every package below

Sources (cite as FILE:line, all cites verified by reading on 2026-12-04):
- MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md`; REG = `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`; HUB = `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md`.
- T079E = `governance/tickets/T-IGX-079-E.md`; T079F = `governance/tickets/T-IGX-079-F.md`; PLAN-F = `governance/tickets/plans/PLAN_T-IGX-079-F.md`; PLAN-E = `governance/tickets/plans/PLAN_T-IGX-079-E.md`; T079G = `governance/tickets/T-IGX-079-G.md`.
- BR = `.tmp/session/II-ORCH-20261204/079F/OWNER_ACCEPTANCE_BRIEFS.md` (session note, not evidence).
- MP package block offsets from the `### II-W*` heading line H: objective H+4, refs H+6, owner H+8, deps H+12, scope H+16, exclusions H+18, outputs H+20, original acceptance H+22, positive H+24, negative H+26, qualification H+28, risk/rollback H+32, evidence H+34, atomic obligations H+36, closure prerequisites H+38, W1 refinement H+40. Verified on W0-05, W2-02 and spot checks.
- MP section lines: gates MP:119-126; entries MP:143-154; MP:156 (gate rules, amended by T-IGX-079-G); gate evidence-owner rows MP:3232-3237; AC rows MP:3238-3251; note MP:3260; population custody MP:3362-3364; W1 baseline contract MP:3366-3368; environment readiness MP:3395-3411; procedural graph MP:3419-3464.

Operator decisions in force (T079G; MP:156, MP:3260): MP ratified (OD-INTELLIGENCE-01); the Operator is the sole opening authority of every GATE-II-*; the MP section 8 owner is the gate evidence owner; FOUNDATION-ACCEPTED is written by the Operator after formal ARCH-FREEZE closure with independent verification (dated when written); W1-01 contributes only its read-only baseline candidate to GATE-II-ENTRY; environment qualification is a separate ticket after EXIT-W1; W1-07 defines "required infrastructure" inside the environment freeze.
Orchestrator-adopted defaults applied: DEC-04, DEC-05, DEC-06, DEC-08, DEC-09, DEC-10, DEC-13, DEC-15, DEC-16, DEC-18, DEC-22..DEC-29 (HUB section 8).

**Hub defaults DEC-22..DEC-29 (HUB section 8) supersede any contrary wording in this file:** DEC-22 package acceptance = Operator after independent audit; DEC-23 gate/ENV records under `docs/project/maintainers/qualification/intelligence_x/gates/`; DEC-24 W1 ticket-only, W2+ product paths need a SPEC with independent-pass:pre; DEC-25 G6 or `independent-quality-auditor` (fresh session) required for T-IGX-129-A and every T-IGX-130-*; DEC-26 130-F = Operator decision record, W9-08 publishes the gate record and completes AC-14; DEC-27 MP section 8 rows govern AC attribution; DEC-28 GATE-II-ENTERPRISE uses W8-side AC-10 evidence, W9-04 completes AC-10; DEC-29 live calls only via existing configured providers, budget in the ticket. Where a package below says "proper authority", "UNKNOWN" record path or "see Open items" for these topics, the matching default applies.

Abbreviations used inside package bullets:
- VAL = ticket validators, one `uv` run at a time, process-scoped PATH adjustment only if `uv` is not on PATH:
  (1) `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-<NNN>-<L>.md`
  (2) `uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-<NNN>-<L>.md --plan governance/tickets/plans/PLAN_T-IGX-<NNN>-<L>.md`
  (3) `uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-<NNN>-<L>.md --plan governance/tickets/plans/PLAN_T-IGX-<NNN>-<L>.md`
  (4) `uv run python scripts/docs/check_docs_domain_pairs.py` (docs paths touched; as in T079F:23-29)
  (5) `uv run python -m scripts.governance.igx_gov ticket` (the existing tickets run it with `--profile smoke`, T079F:28).
- AGENTS = orchestrator (scaffolds ticket, never commits, ROLE:26 via HUB:30); `igx-architect` (plan + digest); Operator (human: `Approved:` line on the plan digest, package acceptance, gate opening; no gate or other approval substitutes, MP:156); `igx-implementer` (own worktree `<parent>/_wt/<repo>/<slug>`, commits only on its worktree branch with `Ref: governance/tickets/T-IGX-<NNN>-<L>.md`, English messages); `igx-reviewer` (read-only diff review, not G6); `independent-quality-auditor` (fresh separate session, `declares_g6_pass: false`; DEC-10 internal independence); push, PR, merge, branch integration: human only.
- ESC-STD = escalation triggers common to all packages: unplanned architecture; edit outside the ticket write-set; plan/rules/MP contradiction; forbidden action (push, PR, merge, gate opening, writing an `Approved:` line); missing authority, access or evidence; any need for Docker, new vendor integration, production configuration or secrets (operator freeze C10/C15, `intergrax-core.md`); a second uv/pytest worker; precondition drift after re-pin (re-pin sources and SHA before every batch, MP:80).
- Common lifecycle per package (HUB:62-80): ticket scaffold, plan + digest, Operator `Approved:` line, File Exchange SPEC only when a product path is touched or the Operator names the route (DEC-17, DEC-20; one active implementation SPEC per roadmap, FX:16), implementation in worktree, independent review, fresh-session audit, REPORT, `igx_gov ticket`, register row update under approved ticket scope, human push/PR/merge. CONDITIONAL is not Approved.
- Execution is serial: one active implementation SPEC per roadmap, one uv/pytest at a time. "Lane" in each package shows logical order-independence only.

---

## W0 — Documents and ratification readiness (6)

- Entry gate and decision ticket: AUTH-W0 (external authorized input, MP:3423; ENTRY-W0 = AUTH-W0, MP:3427). W0 documentation proceeds under a "separate authorized W0 documentation scope" (MP:145, MP:260-style authority per ticket). No separate decision ticket; each package ticket is its own scope.
- Exit node: EXIT-W0 = W0-01..06 (MP:3428). EXIT-W0 feeds ENTRY-W1 (with GATE-II-ENTRY, MP:3429), GATE-II-ARCH (with EXIT-W1, MP:3447) and ENV-QUALIFIED is not fed by it (ENV-QUALIFIED = EXIT-W1 + II-W0-05, MP:3448).
- Wave preconditions: W0 documents do not need ARCH-FREEZE closure when they have their own authority (MP:76); no runtime benchmark and no wait for W1 (MP:3360); a proposal alone cannot close W0-05 or W0-06 (MP:3360); W0 document review is not a behavioral PASS (MP:3391). W0 count in REG: 4/6 closed (REG:29-32).
- Execution order (serial): W0-01..04 closed; W0-05 then W0-06 (W0-06 depends on W0-05, MP:444). W0-05 and W0-06 are blocked on external authority (below); no agent step is executable until the blockers clear except read-only re-pinning.
- Wave exit evidence checklist: W0-05 accepted with formal G6 and owner acceptances recorded; W0-06 accepted with owner acceptances R0, R4-R11 recorded as Operator statements and an `Approved:` line; REG rows updated by approved ticket scope; EXIT-W0 recorded; FOUNDATION-ACCEPTED is NOT part of EXIT-W0 (external AF/EC evidence, MP:3419).

### II-W0-01 — Three-layer strategic architecture (MP:222)
- CLOSED (T-IGX-079-D, formal G6 `II-W0-A-FORMAL-G6-01`, OD-II-W0-A-CLOSURE-01; REG:47). No work. Deliverable `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-01_LAYER_TIER_BOUNDARIES.md`.

### II-W0-02 — Intelligence capability contract (MP:264)
- CLOSED (T-IGX-079-D, same closure; REG:48). No work. Deliverable `.../w0/II-W0-02_CAPABILITY_CONTRACT.md`.

### II-W0-03 — Twelve architectural invariants (MP:306)
- CLOSED (T-IGX-079-D, documentary with W1 deferral of II-INV-05 message extension; REG:49). No work. Deliverable `.../w0/II-W0-03_INVARIANT_TRACEABILITY.md`.

### II-W0-04 — Ownership model (MP:348)
- CLOSED (T-IGX-079-D, documentary with W1 deferral of row 9; F-W0A-10 record-only; REG:50). No work. Deliverable `.../w0/II-W0-04_SEMANTIC_OWNERSHIP.md`. W1 inherits the deferrals (W1-04, W1-07).

### II-W0-05 — Main architecture documentation (MP:390)
- Ticket / plan file / worktree slug: T-IGX-079-E (existing, lifecycle `in_progress`, T079E:32) / `governance/tickets/plans/PLAN_T-IGX-079-E.md` (digest `b40163343535234fc2c241faa4f2b423232147e0463e4e6d77cb7f35bce9632c`, Approved by Operator 2026-11-28, T079E:9-13) / new worktree slug `ii-w0-05` if a new worktree is needed (earlier batches used other slugs, T079E:48,50).
- Entry checks: wave entry AUTH-W0; deps II-W0-02, 03, 04 (MP:402) all closed (REG:48-50); extra: no II-W0-06, W1, product code, executable environment trials or gate opening in this ticket (T079E:5,28). Current blockers (latest checkpoint `II-W0-CURRENT-HEAD-BLOCKER-REQUALIFICATION-02`, T079E:36, at development tip `0f842fab6941456dfa009c05116a8a9fc5d5fb5f`): TEN-IDENTITY exit 1, signature SAME; TEN-FINAL exit 1, signature SAME; ENT-A-PRD-01 exit 1, signature CHANGED (health 0.89 below 0.9; blockers present (1); Qdrant needs optional extra `vector-qdrant` not installed in local venv; environment attribution unresolved; no install under freeze); EVOL-X manifest unavailable, A8 FAIL / `EVOL_X_ACCEPTED_BASELINE_UNAVAILABLE`; formal G6 NOT_REACHED. Authority status (T079E:70): EVOL-X manifest acceptance AUTHORITY_UNAVAILABLE; TEN-IDENTITY, TEN-FINAL, ENT-A-PRD-01 AUTHORITY_REQUIRED, owner acceptance not recorded. R2 section C (4)-(5) not established; Phase B steps 5-8 not executed; Phase B step 4 independent review PASS at `6ae8b58b6` (T079E:95). Next action per T079E:36: external authority only.
- Objective: Prepare and formally adopt the architecture, roadmap and navigation through authorized tickets (MP:394).
- Deliverables / evidence: reviewed document set, adoption register, link/anchor results, digest approval and authorized publication records, environment trial specification (MP:410); evidence records exact reviewed source/candidate identity, actual review procedure, result, limitations (MP:424). Existing: documentary candidate published at `57e8bf769a53c2858b49a48702103c0855625f67` (REG:51); trial specification `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md` (specification only, no ENV-QUALIFIED, D5:7).
- Acceptance criteria: (1) canonical cross-links and approved status; no duplicate semantics (MP:412); (2) canonical paths and SSOT links agree, historical evidence intact, plan approval explicit (MP:414); (3) negative: reject stale links, duplicate WBS, invented approval, unapproved writes, and treating plan preparation as environment qualification (MP:416); (4) outputs listed in MP:410 present; (5) all explicit prerequisites accepted and evidence reviewed by proper authority; wave exit gate is not an input (MP:428); (6) ticket-level closure predicates still unresolved: EVOL-X A8 accepted manifest or competent disposition, owner acceptances for TEN-IDENTITY, TEN-FINAL, ENT-A-PRD-01, formal G6 by independent auditor with Operator `ready_for_audit` (T079E:64); (7) environment qualification PLAN accepted here, executable proof is NOT a closure condition (MP:156).
- Traceability: refs II-AC-13 (MP:396; AC row MP:3250: W0-05 evidence = reviewed document set, adoption register, link/anchor results, digest approval, publication records, environment trial specification); atomic obligations none direct (MP:426).
- Write-set: the approved 50-path documentary write-set enumerated in PLAN-E:291-347 (deliverables D2/D4/D5 under `docs/project/maintainers/qualification/intelligence_x/`, ticket, REG row). Remaining closure work is expected ticket-checkpoint only (prior closure batches, T079E:81,83,95); any other path is out of write-set and escalates. Protected normative blobs unchanged (T079E:5).
- Verification: VAL (1)-(5) per PLAN-E:401 qualification contract (includes `tests/qualification/pdc_x/p6_repair/test_p6r_feature_docs.py`, T079E:24); diagnostic re-runs of TEN-IDENTITY, TEN-FINAL, ENT-A-PRD-01 and EVOL-X A8 only at a re-pinned SHA after an authority change (historical Q01-Q07 are not rebound to current HEAD without re-execution, REG:35). Independence: `igx-reviewer` diff review; fresh-session `independent-quality-auditor` formal G6 only when the Operator sets `ready_for_audit`.
- Agents and authority: existing W0-05 owner role "Documentation / architecture owners" (MP:398); implementer for any residual edit; reviewer; auditor; Operator accepts and records closure; domain owners EVOL-X, TENANT-X, ENT-AUDIT-X must supply their acceptances (the agents may not substitute). Gate: none opened by this package.
- Exclusions: no runtime/product changes or self-approval; no semantic edits to external program plans or predicates; W0-06 owns dependency amendments (MP:408); out of scope also gate opening, ENV-QUALIFIED declaration, execution of trial families (T079E:28).
- Rollback: restore only the authorized document delta (MP:422); PLAN-E:528 Rollback section.
- Escalation triggers: ESC-STD plus: any claim of owner acceptance not recorded as an owner statement; any request to install `vector-qdrant` or other optional extras (freeze); any request to write an A8 baseline (`--write-baseline`) or accept the `NOT_ACCEPTED` manifest proposal without competent authority; transition to `quality_gate` while owner acceptances are open (T079E:62).
- Lane: serial; before W0-06.

### II-W0-06 — Roadmap dependency amendments (MP:432)
- Ticket / plan file / worktree slug: T-IGX-079-F (existing, `plan_pending`, T079F:48) / `governance/tickets/plans/PLAN_T-IGX-079-F.md` (digest `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0`; recomputed unchanged 2026-12-04 per BR:3) / slug `ii-w0-06`. REG:52 still shows the ticket as "-" (stale; HUB DEC-11).
- Entry checks: wave entry AUTH-W0; dep II-W0-05 accepted (MP:444), currently open; Operator digest approval is CONDITIONAL, with no `Approved:` line (T079F:52): the approval line is deferred until the owner acceptances for proposal section 9.5 rows 5-11 and the EQO classification acceptance are recorded, and it must bind the same digest or approval is re-requested if the plan changes. PENDING owner statements (none accepted, none to be marked accepted by an agent; BR:4): R0 role declaration (Operator states which owner roles are held: EQO, ARCH-FREEZE/AF, governance, Roadmap authority, SFX, SEF; precondition of the others); R4 source binding of EQO C01-C25 and SFX inputs (row 4, predecessor of row 5); R5 `SCOPED_FOUNDATION_ACCEPTANCE` manifest v1.2 as the S1 definition only (not S2/S3); R6 EQO C01-C25 applicability classification (10 REQUIRED, 12 SCOPED, 2 INHERITED, C25 NO_ADDITIONAL_GATE; depends on R5); R7 INTELLIGENCE-X registration in the global roadmap with AF-EXCL and SCEN-EXCL exclusions (depends on R5, R6); R8 SFX overlay (SFX-P5+ additionally requires GATE-INTELLIGENCE-CONSUME; depends on R7); R9 SEF overlay (depends on R7); R10 II-FIND-11 reconciliation contract for T-IGX-070-C (depends on R8; does not modify T-IGX-070-C); R11 II-FIND-12 clarification (depends on R7). R1-R3 are W0-B rows, out of this set. Actual GATE-II-ENTRY must NOT be used as a prerequisite to W0-06 (MP:458). S2 (ARCH-FREEZE closure evidence) is not required to approve the definition (MP:448).
- Objective: Prepare and obtain authorized adoption of the cross-program amendments in MP section 4, including every mandatory-stage quantifier and SFX fast-start reference (MP:436).
- Deliverables / evidence: owner-approved dependency overlay or versioned amendments, before/after DAG, preserved historical digests; approved Foundation binding (ID, owner, source, verdict, evidence locator, pending evidence status); external reconciliation records with exact before/after predecessor sets (MP:452, MP:466). Binding definition: MP:109 (finite, versioned, Operator + affected AF/EC owner approved; zero undefined mandatory criteria at gate opening).
- Acceptance criteria: (1) ARCH-FREEZE, EQO, SFX and SEF dependency changes explicitly ratified; no cycle (MP:454); (2) INTELLIGENCE-X follows Foundation; SFX-P5+ requires both entry conditions after adoption, with independent SEF work preserved (MP:456); (3) approved finite criteria manifest; affected owners reconcile II-FIND-11/12; authorized overlays preserve historical predicates and digests (MP:456, MP:460); (4) negative: reject dependency cycles, silent digest changes, expansion of ARCH-FREEZE or SCENARIO-GATE, bypass of HO-2 (MP:458); (5) negative: reject undefined criteria, inferred acceptance, missing authority, using actual GATE-II-ENTRY as a prerequisite (MP:458); (6) explicit prerequisites accepted, evidence reviewed by proper authority (MP:470); (7) per DEC-08 II-FIND-11/12 are closed by the R10/R11 owner acceptances and rechecked at ENTRY-W8.
- Traceability: II-AC-13 (MP:438; AC row MP:3250); atomic obligations none direct (MP:468); MP sections 4, 4.1, 4.2 (MP:97-113); open findings II-FIND-11, II-FIND-12 (MP:113); DEC-19 (344 procedural edges, count once during review).
- Write-set: exactly PLAN-F:30-37 rows 1-8: `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`; `governance/tickets/plans/SFX-MASTER-PLAN.md`; `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md`; `docs/project/maintainers/qualification/scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md`; `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`; `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_FIND11_FIND12_RECONCILIATION_RECORD.md` (created only at execution under separate SFX/governance/roadmap authority, no backdating); `governance/tickets/T-IGX-079-F.md`. Not in write-set: `governance/tickets/T-IGX-070-C.md` (conditional separate authority, PLAN-F:41) and the master plan.
- Verification: ticket test contract T079F:23-29 (plan_digest, verify_plan_approval, verify_ticket_lifecycle, check_docs_domain_pairs, igx_gov ticket `--profile smoke`) and plan Q07 exact-write-set check, Q08 `git diff --check` (PLAN-F:99-100). Independence: `igx-reviewer`, then fresh-session `independent-quality-auditor`; formal G6 where the ticket requires it (T079F:11); Operator closure.
- Agents and authority: implementer (worktree `ii-w0-06`) appends checkpoint `II-W0-C-OWNER-ACCEPTANCES-01` with verbatim Operator quotes only after the Operator has stated them, then the `Approved: operator @ <ISO with offset>` line followed by the digest, lifecycle `plan_approved` (BR:66-68); all authored-by-Operator statements; owners per row are the Operator in the declared roles (R0) - the BR flags the single-person risk and that independence comes only from later G6/audit. Reviewer, auditor as above. No agent opens a gate or records FOUNDATION-ACCEPTED.
- Exclusions: no unilateral edit of protected roadmap or approved plans (a formally authorized amendment is in scope); no historical approval rewrite; no change to Foundation acceptance or live admission (MP:450). Out of scope per T079F:44: executable W1, product code, gate opening, actual Foundation S2/S3 satisfaction, EQO closure matrix edits, SFX approval restoration or T-IGX-070-C backdating, protected AF records, self-certification.
- Rollback: do not activate the new stage until formally adopted (MP:464); PLAN-F holds the rollback section (not re-read here: UNVERIFIED line); revert the authorized document delta on the worktree branch before human merge.
- Escalation triggers: ESC-STD plus: any owner statement missing or paraphrased by an agent; any plan change after digest approval (re-request approval, T079F:52); any edit to protected roadmap/SFX/SEF files before the Approved line; any touch of T-IGX-070-C; EQO applicability undefined; inference that historical PASS_SCOPED equals acceptance (MP:109).
- Lane: after W0-05; serial.

---

## W1 — As-built baseline (7)

- Entry gate and decision ticket: ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY (MP:3429); GATE-II-ENTRY decision record = T-IGX-130-A (section "Gate and environment tickets"). Before GATE-II-ENTRY, W1 is read-only or proposal-only (MP:38); executable W1 starts only after the gate (T079G DEC-21 text). Planning and ticket scaffolding may precede; the `Approved:` line, SPEC and implementation wait for ENTRY-W1.
- Exit node: EXIT-W1 = W1-01..07 (MP:3430). Feeds ENV-QUALIFIED (with II-W0-05, MP:3448) and GATE-II-ARCH (with EXIT-W0, MP:3447).
- Wave-level preconditions: authorized viable environment and W1 baseline contract recorded (exact accepted Foundation baseline, allowed environment, admitted fixtures, safe read/execution scope, MP:156, MP:3368); W1 review and test commands bound by each W1 ticket, W1-07 is not their prerequisite (MP:93); W1 write areas are documents and evidence under `docs/project/maintainers/qualification/intelligence_x/w1/` plus ticket and plan; read-only on `intergrax/`, `agents/`, `applications/` (MP:38 "no unapproved code changes", MP:492); `.tmp` W1-01/W1-02 proposals are inputs only (HUB:27). Population custody (four populations, MP:3364) must have a named human custody party (DEC-10, DEC-18) before W1-05 Approved line.
- Execution order (serial, recommended): W1-01 alone; then W1-03, W1-05 (critical path to W1-06); W1-06; then W1-02, W1-04; W1-07 last. Lanes A (02), B (03), C (04), D (05) are logically order-independent after W1-01.
- Wave exit evidence checklist: all seven packages accepted with exact SHA and independent audit; baseline manifests, custody protocol, contamination procedure locked (MP:746); W1-07 refinement records for W2..W9 approved by the Operator (DEC-13); exit-evidence template and thresholds (DEC-15), Budget owner paths (DEC-04), W7 telemetry list (DEC-05), "required infrastructure" within the freeze (T079G DEC-07 note) all present in W1-07 outputs; environment trial protocol locked (MP:742); REG rows updated; EXIT-W1 recorded; then ENV-QUALIFIED (T-IGX-129-A) and GATE-II-ARCH (T-IGX-130-B).

### II-W1-01 — Mechanism and contract inventory (MP:474)
- Ticket / plan file / worktree slug: T-IGX-120-A / `governance/tickets/plans/PLAN_T-IGX-120-A.md` / `ii-w1-01`.
- Entry checks: ENTRY-W1 open (EXIT-W0 + GATE-II-ENTRY recorded in T-IGX-130-A); deps II-W0-01..06 (MP:486), W0-05 and W0-06 currently open; accepted Foundation SHA and authorized W1 (MP:488); W1 baseline ticket/method approved (MP:514); exact accepted Foundation baseline, allowed environment, admitted fixtures recorded (MP:3368). Pre-entry read-only baseline candidate is the only contribution to GATE-II-ENTRY (T079G DEC-21).
- Objective: Inventory relevant implementation, contracts, host composition, registered capabilities, tests and qualification records at the accepted Foundation SHA (MP:478).
- Deliverables / evidence: path- and symbol-level inventory, reachability hypotheses, owner and test references, explicit missing evidence (MP:494); record exact reviewed source identity, procedure, result, limitations (MP:508).
- Acceptance criteria: (1) code, contracts, host consumers, tests and existing tickets mapped (MP:496); (2) every pillar and package has a source-backed inventory entry or a precise gap (MP:498); (3) negative: reject treating a class, test filename or historical PASS as reachable qualified behavior (MP:500); (4) inventory independently reproduced with the W1 method of MP section 9 (MP:502); (5) closure: prerequisites accepted, evidence reviewed by proper authority, wave exit gate not an input (MP:512).
- Traceability: II-OPR-01; final II-AC-01 (MP:480; AC row MP:3238); atomic none direct (MP:510).
- Write-set: new documents under `docs/project/maintainers/qualification/intelligence_x/w1/` (file names UNKNOWN until the ticket; proposed pattern `II-W1-01_<NAME>.md` mirroring the w0 naming), `governance/tickets/T-IGX-120-A.md`, `governance/tickets/plans/PLAN_T-IGX-120-A.md`. Read-only on product code.
- Verification: VAL (1)-(5); inventory reproduction command(s) bound by the ticket (MP:93; none exist yet: UNKNOWN). Independence: `igx-reviewer`; fresh-session `independent-quality-auditor` reproduces the inventory (MP:502).
- Agents and authority: implementer in worktree `ii-w1-01`; domain owners supply owner references (MP:482); reviewer; auditor; Operator accepts (package acceptance by "proper authority", identity UNVERIFIED, MP:512); Operator opens GATE-II-ENTRY separately.
- Exclusions: no unapproved code changes; no invented qualification or live production admission (MP:492).
- Rollback: mark unknowns and expand the scoped inventory before approving work (MP:506); revert the document delta.
- Escalation triggers: ESC-STD plus: Foundation SHA not an ancestor of the pinned development HEAD (re-pin, `merge-base --is-ancestor`); using the `.tmp` proposal as evidence; missing mandatory prerequisite found (blocks affected packages, MP:80).
- Lane: first, alone.

### II-W1-02 — Documentation/code reconciliation (MP:516)
- Ticket / plan file / worktree slug: T-IGX-120-B / `governance/tickets/plans/PLAN_T-IGX-120-B.md` / `ii-w1-02`.
- Entry checks: ENTRY-W1; dep II-W1-01 accepted (MP:528); `.tmp` W1-02 proposal is input only.
- Objective: Reconcile historical II-AUD-01..07 and current documents against actual source and owner evidence (MP:520).
- Deliverables / evidence: finding-by-finding historical/current comparison and proposed owner-specific corrections (MP:536, MP:550). Inputs II-AUD-01..07 are historical until replayed (MP:3252-3258).
- Acceptance criteria: (1) II-AUD-01 and other stale claims resolved with evidence (MP:538); (2) AW dispatch/recovery ports, authority and consumer dependencies receive explicit supported dispositions (MP:540); (3) negative: reject stale maturity promotions or false claims of absent runtime (MP:542); (4) distinguish code presence, wiring and behavior (MP:532); (5) independently reproduced via W1 method (MP:544).
- Traceability: II-AUD-01..07, final II-AC-01 (MP:522); atomic none direct (MP:552).
- Write-set: documents under `.../intelligence_x/w1/` (names UNKNOWN), ticket, plan. Owner-specific corrections are PROPOSED in the outputs, not applied to owner documents (MP:536); applying them needs a separate authorized ticket.
- Verification: VAL (1)-(5); reconciliation reproduction commands bound by ticket. Independence: `igx-reviewer`, `independent-quality-auditor` fresh session.
- Agents and authority: implementer `ii-w1-02`; domain owners (MP:524); Operator accepts.
- Exclusions: no unapproved code changes; no invented qualification (MP:534).
- Rollback: preserve historical findings and issue scoped corrections only (MP:548).
- Escalation triggers: ESC-STD plus: a finding that requires editing a protected architecture or owner document; evidence that a historical claim is true or false only at a different SHA (re-pin).
- Lane: A (after W1-01).

### II-W1-03 — Runtime connectivity audit (MP:558)
- Ticket / plan file / worktree slug: T-IGX-120-C / `governance/tickets/plans/PLAN_T-IGX-120-C.md` / `ii-w1-03`.
- Entry checks: ENTRY-W1; dep II-W1-01 accepted (MP:570); authorized viable environment for admitted runtime probes (MP:156); extra: probes must not call production providers or add vendors under the freeze (UNKNOWN authorization, see Open items).
- Objective: Trace a representative accepted goal through host composition, Execution, Nexus/UAEP, tools, evidence and verification (MP:562).
- Deliverables / evidence: reachability and call-path map with admitted runtime probes, identity and receipt references (MP:578, MP:592); unbound ports and bypass candidates enumerated (MP:574).
- Acceptance criteria: (1) trace admission-to-outcome, identify unbound ports and bypass risks (MP:580); (2) trace shows the actual authoritative entrypoint and effects, or a reproducible missing link (MP:582); (3) negative: reject mock-only wiring proof, direct adapter invocation, unverifiable identity (MP:584); (4) independently reproduced via W1 method (MP:586).
- Traceability: II-03, II-OPR-01; final II-AC-01 (MP:564); atomic none direct (MP:594).
- Write-set: documents and raw proof references (`.tmp/proof/<id>/<run>/` per core rules, digests referenced from `.../w1/` documents), ticket, plan. Read-only on product code.
- Verification: VAL (1)-(5); probe commands bound by the ticket, one uv/pytest at a time. Independence: `igx-reviewer`; auditor re-runs a sample of probes in a fresh session.
- Agents and authority: implementer `ii-w1-03`; owners Execution, Nexus, UAEP, Tools, AW (MP:566); Operator accepts.
- Exclusions: no unapproved code changes; no live production admission (MP:576).
- Rollback: hold affected packages until wired or re-planned (MP:590).
- Escalation triggers: ESC-STD plus: a probe requires a code change or production side effect; a mandatory W2 prerequisite is found absent (feeds W1-07 sequence amendment).
- Lane: B (after W1-01); feeds W1-06.

### II-W1-04 — Duplicate responsibility audit (MP:600)
- Ticket / plan file / worktree slug: T-IGX-120-D / `governance/tickets/plans/PLAN_T-IGX-120-D.md` / `ii-w1-04`.
- Entry checks: ENTRY-W1; dep II-W1-01 accepted (MP:612). Input: W0-04 deferrals (row 9, F-W0A-10; REG:50).
- Objective: Compare the inventory of contracts, state, schedulers, cognition, decision and recovery mechanisms by concern and authority (MP:604).
- Deliverables / evidence: overlap/conflict matrix with source evidence and one owner per concern (MP:620, MP:634).
- Acceptance criteria: (1) overlap matrix; no second owner or runtime planned (MP:622); (2) every proposed extension assigned to an existing owner or a justified new capability without competing authority (MP:624); (3) negative: reject a second lifecycle, policy store, goal identity or control plane (MP:626); (4) independently reproduced via W1 method (MP:628). Feeds DEC-04: ExecutionAuthorityPolicy (MP:826) and canonical Budget (MP:868) owner paths must be bound in W1-07 from this matrix.
- Traceability: II-OPR-07, II-AC-01, II-INV-12 (MP:606); atomic none direct (MP:636).
- Write-set: documents under `.../w1/` (names UNKNOWN), ticket, plan. Read-only on product code.
- Verification: VAL (1)-(5); EVOL-X owner rules referenced in MP:630 applied as ticket-bound checks (commands UNKNOWN). Independence: `igx-reviewer`, `independent-quality-auditor`.
- Agents and authority: implementer `ii-w1-04`; Architecture / EVOL-X owner (MP:608); Operator accepts.
- Exclusions: no unapproved code changes (MP:618).
- Rollback: reject duplicate design and reassign scope (MP:632).
- Escalation triggers: ESC-STD plus: a concern with two competing owners that the matrix cannot resolve (owner decision needed); a proposed new capability that duplicates an existing mechanism.
- Lane: C (after W1-01).

### II-W1-05 — Reference workload suite (MP:642)
- Ticket / plan file / worktree slug: T-IGX-120-E / `governance/tickets/plans/PLAN_T-IGX-120-E.md` / `ii-w1-05`.
- Entry checks: ENTRY-W1; dep II-W1-01 accepted (MP:654); custody party for the four populations named in the ticket (human, DEC-10; DEC-18 binds custody here) before the Approved line; extra: final W9 held-out content must never enter implementer context or the repo (MP:3364), so only manifests and digests are repo artifacts (derived constraint, UNVERIFIED storage location of sealed content).
- Objective: Design and seal six reference families with independent oracles, failure taxonomy, datasets, repeated-trial methodology and workload profiles (MP:646), and seal the four populations and custody contract of MP section 9 (MP:658).
- Deliverables / evidence: versioned fixture manifest, development/tuning/held-out separation, sample rules, metric definitions, negative oracles; versioned four-population manifests, disjointness and custody protocol, blind baseline/reveal authority, contamination-negative procedure (MP:662, MP:676). Families REF-II-01..06 (MP:3375, MP:3226-3231).
- Acceptance criteria: (1) reproducible task sets, seeds, oracles, failure taxonomy and held-out split (MP:664); (2) an independent runner can reproduce a task and classify safe stop versus false completion (MP:666); (3) an independent reviewer can verify versioned split manifests, access/reveal policy and reproduce allowed fixtures without exposing final content (MP:666); (4) negative: reject leaked held-out outcomes, unbounded resources, unsafe live effects, ambiguous oracle (MP:668); (5) negative: reject overlap and material equivalents, final leakage, untracked reveal, exposure to adaptation; contamination detection tested (MP:668); (6) four populations: development, tuning, wave qualification, final W9 held-out, none interchangeable (MP:3364); (7) independently reproduced via W1 method (MP:670).
- Traceability: II-OPR-03, II-OPR-04, II-AC-11, II-OPR-07 (MP:648); final II-AC-11 (AC row MP:3248); atomic II-OPR-03.01, II-OPR-07.03 (MP:678).
- Write-set: manifests, protocols and documents under `.../w1/` (names UNKNOWN), ticket, plan; sealed final-population content stays in independent custody outside tracked trees; read-only on product code.
- Verification: VAL (1)-(5); reproduction of allowed fixtures by command bound in the ticket. Independence: custody party plus `igx-reviewer`; `independent-quality-auditor` fresh session as independent runner/reviewer for the allowed fixtures.
- Agents and authority: implementer `ii-w1-05`; owner Evaluation / domain adopters (MP:650); named human custody party; Operator accepts.
- Exclusions: no unapproved code changes; no invented qualification (MP:660).
- Rollback: re-seal before target trials and record changes (MP:674).
- Escalation triggers: ESC-STD plus: custody party unnamed; any overlap or material equivalent between populations; a proposed oracle that needs a live external effect or a new vendor (freeze).
- Lane: D (after W1-01); feeds W1-06.

### II-W1-06 — Measure existing harness (MP:684)
- Ticket / plan file / worktree slug: T-IGX-120-F / `governance/tickets/plans/PLAN_T-IGX-120-F.md` / `ii-w1-06`.
- Entry checks: ENTRY-W1; deps II-W1-03, II-W1-05 accepted (MP:696); viable authorized environment (MP:156); custody log opened (W1-05); matched blind final-population baseline only if required, under independent custody (MP:700). Extra: provider/model access for measurement runs authorized by the Operator within the freeze (UNKNOWN, see Open items).
- Objective: Execute the baseline through the existing admitted runtime on approved reference workloads (MP:688).
- Deliverables / evidence: raw run receipts, exact environment/profile, per-family statistics and uncertainty, explicit unavailable paths; custody log, manifest IDs, matched baseline linkage, disclosure record (MP:704, MP:718).
- Acceptance criteria: (1) baseline raw trials, outcome, cost, latency, interventions and uncertainty (MP:706); (2) baseline independently reproducible or its bounded nondeterminism quantified (MP:708); (3) raw baseline retained by independent custody; only allowed aggregate feedback released (MP:708); (4) negative: reject synthetic PASS, omitted failed attempts, unmatched model claims, unapproved production calls (MP:710); (5) negative: reject leakage of final tasks, oracles or task-level baseline results to implementers (MP:710).
- Traceability: II-OPR-03, II-OPR-04, II-AC-11 (MP:690); final II-AC-11; atomic II-OPR-03.16 (MP:720).
- Write-set: documents, statistics and receipt indexes under `.../w1/` (names UNKNOWN), ticket, plan; raw receipts under `.tmp/proof/<id>/<run>/` with digests referenced; final-population baseline results stay with custody. Read-only on product code.
- Verification: VAL (1)-(5); trial commands bound by the ticket, one uv/pytest at a time; full run counts and failures recorded. Independence: custody party; `independent-quality-auditor` reproduces or bounds nondeterminism.
- Agents and authority: implementer `ii-w1-06`; owner Qualification (MP:692); custody party; Operator accepts.
- Exclusions: no unapproved code changes; no invented qualification or live production admission (MP:702).
- Rollback: repeat the matched baseline or report non-comparability (MP:716).
- Escalation triggers: ESC-STD plus: any run that needs production calls or paid external access not authorized; environment not viable (stop, record unavailable path); leakage of task-level results to implementer context.
- Lane: after W1-03 and W1-05.

### II-W1-07 — Classify gaps and execution packages (MP:726)
- Ticket / plan file / worktree slug: T-IGX-120-G / `governance/tickets/plans/PLAN_T-IGX-120-G.md` / `ii-w1-07`.
- Entry checks: ENTRY-W1; deps II-W1-02, 03, 04, 06 accepted (MP:738); W1-07 does not depend on W1-05 directly but consumes it through W1-06. Must produce, as required defaults: DEC-04 canonical Budget owner paths and any W4-07/W5-07 split as an approved amendment without renumbering (MP:3415); DEC-05 W7 "required telemetry" as named W6 outputs; DEC-06 W6 extra mechanisms listed per ticket; DEC-13 acceptance as hard precondition of every W2+ Approved line; DEC-15 exit-evidence template and thresholds; DEC-18 population custody lock; "required infrastructure" within the environment freeze, marked as satisfying or not satisfying W8 acceptance (T079G:35).
- Objective: Dispose all 69 packages using source evidence (MP:730).
- Deliverables / evidence: approved per-package refinement records, updated dependency graph, SLO/threshold ledger, gap resolution plan; locked four-population manifests, custody, blind baseline comparison and contamination acceptance before W2 (MP:746, MP:760). Binds execution scopes, prerequisites, tests, thresholds, rollback, authority; locks benchmark and environment trial protocol (MP:742).
- Acceptance criteria: (1) REUSE/WIRING/EXTEND/NEW dispositions (`REUSE_VERIFIED`, `WIRING_REQUIRED`, `EXTENSION_REQUIRED`, `NEW_CAPABILITY_REQUIRED`, MP:38); exact tickets, dependencies, tests, write-sets and acceptance; thresholds locked (MP:748); (2) every mandatory W2 prerequisite available, or an authorized sequence amendment precedes W2; later prerequisites resolved before the affected wave (MP:750); (3) negative: reject unknown mandatory prerequisites, circular plan approval, retroactive threshold changes, unexplained NEW classification (MP:752); (4) the updated graph stays acyclic with all references resolving (MP:3464); (5) W1-07 does not determine acceptance of its own prerequisites (MP:3368); (6) threshold changes before lock keep original obligations and record rationale and authority (MP:3368); (7) independently reproduced via W1 method (MP:754).
- Traceability: II-OPR-01, II-OPR-03, II-OPR-04, II-OPR-07; final II-AC-01 (MP:732); atomic none direct (MP:762); MP section 3.1 prerequisite table (MP:82-91).
- Write-set: refinement records and ledgers under `.../w1/` (one record per W2..W9 package plus graph and threshold ledger; names UNKNOWN), ticket, plan. Any MP or REG edit (sequence amendment, split) is NOT in this write-set and needs its own approved ticket.
- Verification: VAL (1)-(5) plus a graph check (cycle and reference resolution) with command bound in the ticket (UNKNOWN). Independence: `igx-reviewer` plus `independent-quality-auditor` fresh session; author of a refinement record must not approve it (negative case "circular plan approval").
- Agents and authority: implementer `ii-w1-07`; owner Program owner (MP:734); Operator approves the refinement records (DEC-13) and accepts the package; external parties for W6-07, W9-01, 03, 05, 06, 08 are named per package ticket by DEC-10, not here.
- Exclusions: no unapproved code changes; no invented qualification (MP:744).
- Rollback: reopen only affected packages and reapprove the changed plan before delegation (MP:758).
- Escalation triggers: ESC-STD plus: a mandatory prerequisite missing (needs authorized sequence/scope amendment); W4-07 depending on future W5-07 (MP:86, split needed); distributed-infrastructure need conflicting with the freeze (Operator decision before GATE-II-ADAPTIVE, T079G:35); circular approval; any threshold edit after a failed trial.
- Lane: last; serial.

---

## W2 — First vertical slice (6)

- Entry gate and decision ticket: ENTRY-W2 = ENV-QUALIFIED + GATE-II-ARCH (MP:3431). ENV-QUALIFIED via T-IGX-129-A; GATE-II-ARCH decision record via T-IGX-130-B (section "Gate and environment tickets"). Operator opens both; no gate replaces ticket approval (MP:156).
- Exit node: EXIT-W2 = W2-01..06 (MP:3432). Feeds ENTRY-W3 (MP:3433), ENTRY-W4 with EXIT-W3 (MP:3435) and GATE-II-CORE with EXIT-W3, EXIT-W4 (MP:3449; W2-06 is a section 8 producer, MP:3234).
- Wave-level preconditions: W1-07 acceptance is a hard precondition of every W2+ ticket Approved line (DEC-13); W2 plans before it are scoping only. Minimum Foundation availability for W2: admitted host/Execution entry, planner/validator, authorized tool path, canonical evidence, minimum verification and durable recovery; both reference cases feasible without W3-W8 additions (MP:84). W2 uses only development, tuning and wave populations (MP:3364). Write-sets, test commands, thresholds, approval route and rollback come from the W1-07 refinement record for each package (MP:808); W2 runs on the real canonical runtime, cannot finish as schemas or mocks only, no private scheduler (MP:42).
- Execution order (serial, recommended): W2-01; W2-02 (critical); W2-03; W2-04; W2-05; W2-06 last. W2-03 needs only W2-01; W2-04 and W2-05 need only W2-02.
- Wave exit evidence checklist: all six packages accepted with exact SHA, raw results and independent audit; two-case run bundle (deterministic and bounded intelligent) with plan/goal/receipt lineage, timings, model-call count (MP:998); AC-02 and AC-12 contributions (MP:3239, MP:3249); "qualified wave" and "integrated wave evidence" per the DEC-15 template from W1-07 (UNKNOWN until W1-07); previously qualified behavior preserved (MP:3391); REG rows updated; EXIT-W2 recorded. GATE-II-CORE is not decided here (needs EXIT-W3 and EXIT-W4).

### II-W2-01 — Goal and success criteria contract (MP:768)
- Ticket / plan file / worktree slug: T-IGX-121-A / `governance/tickets/plans/PLAN_T-IGX-121-A.md` / `ii-w2-01`.
- Entry checks: ENTRY-W2 open; deps II-W1-01..07 all accepted (MP:780); W1-07 refinement record for W2-01 approved (DEC-13); re-pin sources and owner paths at batch entry (MP:808); extra: no tenant-bound or live-effect fixture without the authorized environment.
- Objective: Map bounded goal, accepted revision, domain criteria and scope onto existing Execution/Cognition types (MP:772).
- Deliverables / evidence: contract mapping, version compatibility and validation fixtures (MP:788, MP:802).
- Acceptance criteria: (1) reuse existing types; accepted objective/criteria/version/scope mapped (MP:790); (2) accepted objective and immutable criteria round-trip with canonical identity; criterion changes require authority (MP:792); (3) negative: reject conflicting criteria, stale revision, tenant mismatch, silent goal mutation (MP:794); (4) positive and negative fixtures executed with W1-bound commands and oracles, raw results preserved (MP:796); (5) distinguish persistent AW goals (MP:784).
- Traceability: II-01, II-OPR-01, II-AC-02, II-INV-01, II-OPR-07; final II-AC-02, II-AC-12 (MP:774); atomic II-OPR-01.01, II-OPR-01.02, II-OPR-07.01 (MP:804).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas UNVERIFIED: Execution contracts, Cognition and AW goals (MP:778, MP:798).
- Verification: VAL (1)-(5); test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session; G6 applicability UNKNOWN (DEC-10).
- Agents and authority: implementer `ii-w2-01`; owner Execution/Cognition + AW (MP:776); Operator approves plan digest and accepts the package.
- Exclusions: no competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification (MP:786).
- Rollback: use existing contract evolution and retain the prior compatible version (MP:800).
- Escalation triggers: ESC-STD plus: a second goal identity would be created; a frozen contract change is needed; W1-07 binding missing or contradicts MP.
- Lane: first.

### II-W2-02 — Goal-to-Execution binding (MP:810)
- Ticket / plan file / worktree slug: T-IGX-121-B / `governance/tickets/plans/PLAN_T-IGX-121-B.md` / `ii-w2-02`.
- Entry checks: ENTRY-W2; dep II-W2-01 accepted (MP:822); W1-07 record approved (DEC-13); ExecutionAuthorityPolicy owner path bound in W1-07 (DEC-04, MP:826).
- Objective: Bind the accepted goal to canonical Execution admission, parent/child identity and lifecycle (MP:814).
- Deliverables / evidence: admitted execution trace with identity and parent/child evidence; exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence (MP:830, MP:844).
- Acceptance criteria: (1) one admitted root; correct identity and child lineage (MP:832); (2) one root admits children with correct correlation and no direct execution path (MP:834); (3) implicit DefaultStrictAuthorityPolicy exercised, including None versus empty scopes and immediate-parent comparison; allow and deny under configured policy; actual ChildAuthorityResolution causally bound to admission (MP:834); (4) negative: reject unadmitted child, mismatched parent, competing execution identity (MP:836); (5) negative: reject missing or bypassed checkpoint, invalid or unresolvable configured policy, forged resolution, unauthorized effects; lack of explicit configuration is not denial and no new custom strategy is required (MP:836); (6) fixtures executed with W1-bound commands, raw results preserved (MP:838); (7) every child request passes the non-disableable ExecutionAuthorityPolicy checkpoint; Governance decisions stay separate (MP:826).
- Traceability: II-01, II-OPR-01, II-INV-02; final II-AC-01 (MP:816); atomic II-OPR-01.08 (MP:846).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas UNVERIFIED: Execution admission, UEA, Nexus, UAEP, host execution, ExecutionAuthorityPolicy, Governance (MP:818, MP:820, MP:840).
- Verification: VAL (1)-(5); test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: implementer `ii-w2-02`; owner Execution (MP:818); Operator approves and accepts.
- Exclusions: MP:828 (no competing owner/runtime, unauthorized side effect, unapproved frozen-contract change, premature certification).
- Rollback: disable the new binding and retain the canonical execution path (MP:842).
- Escalation triggers: ESC-STD plus: identity fork that could duplicate effects; need to disable or weaken the checkpoint; host port composition requiring a new owner.
- Lane: A (critical).

### II-W2-03 — Goal authorization and budget (MP:852)
- Ticket / plan file / worktree slug: T-IGX-121-C / `governance/tickets/plans/PLAN_T-IGX-121-C.md` / `ii-w2-03`.
- Entry checks: ENTRY-W2; dep II-W2-01 accepted (MP:864); W1-07 record approved and canonical Budget owner paths bound (DEC-04, MP:868); HITL approver named in the ticket (UNKNOWN identity).
- Objective: Bind authorization, autonomy envelope, budget and deadline at admission (MP:856).
- Deliverables / evidence: positive/negative policy and budget receipts including required HITL; policy identity/configuration/default traces with negative bypass evidence; Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope (MP:872, MP:886).
- Acceptance criteria: (1) negative tests for denied scope and budget; no silent grants (MP:874); (2) permitted goal and bounded child work execute; budget/permission checked again for new effects (MP:876); (3) DefaultStrictAuthorityPolicy and configured-policy allow/deny exercised; ChildAuthorityResolution causally bound to admission (MP:876); (4) required reservation authorized before child admission; Budget receipts conserve parent allocation and settlement under declared scope (MP:876); (5) negative: reject unauthorized scope expansion, caller-supplied identity conflicts, denied actions through delegation, exhausted budget (MP:878); (6) negative: reject missing or bypassed checkpoint, invalid policy, forged resolution, unauthorized effects (MP:878); (7) negative: reject admission without bounded reservation, competing ledger, inconsistent worker/context counters used as canonical accounting (MP:878); (8) fixtures executed with W1-bound commands (MP:880).
- Traceability: II-OPR-01, II-INV-04, II-OPR-02; final II-AC-05, II-AC-09, II-AC-10 (MP:858); atomic II-OPR-01.03, 01.05, 01.06, 01.07, 02.02 (MP:888).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas UNVERIFIED: Governance, security, Execution, canonical Budget subsystem; Capacity and AW retain scoped envelopes (MP:860, MP:862, MP:868).
- Verification: VAL (1)-(5); test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: implementer `ii-w2-03`; owner Governance / Execution (MP:860); HITL decisions are human; Operator approves and accepts.
- Exclusions: MP:870.
- Rollback: fail closed and revert the changed binding (MP:884).
- Escalation triggers: ESC-STD plus: a second budget ledger or owner needed; privilege or budget amplification observed; W4-07/W5-07 aggregate-limit overlap unresolved by W1-07.
- Lane: B (after W2-01).

### II-W2-04 — Progress and completion projection (MP:894)
- Ticket / plan file / worktree slug: T-IGX-121-D / `governance/tickets/plans/PLAN_T-IGX-121-D.md` / `ii-w2-04`.
- Entry checks: ENTRY-W2; dep II-W2-02 accepted (MP:906); W1-07 record approved.
- Objective: Project progress and completion from canonical accepted criteria, evidence and execution facts (MP:898).
- Deliverables / evidence: reconstructed trace and criterion coverage records for complete and incomplete goals (MP:914, MP:928).
- Acceptance criteria: (1) reconstruct criteria coverage and explicit incomplete result (MP:916); (2) verified completion only when every mandatory criterion has valid current evidence (MP:918); (3) negative: reject missing, stale or fabricated evidence and progress inferred from number of steps (MP:920); (4) fixtures executed with W1-bound commands (MP:922); (5) expose remaining work and blocker (MP:910).
- Traceability: II-01, II-09, II-OPR-01, II-OPR-05, II-INV-06; final II-AC-02, II-AC-09 (MP:900); atomic II-OPR-01.09, 05.01, 05.09 (MP:930).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas UNVERIFIED: Execution, Proof Receipts, Observability, Decision Verification (MP:902, MP:904).
- Verification: VAL (1)-(5); test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: implementer `ii-w2-04`; owner Execution / evidence owners (MP:902); Operator approves and accepts.
- Exclusions: MP:912.
- Rollback: disable the projection and retain authoritative facts (MP:926).
- Escalation triggers: ESC-STD plus: false completion observed; evidence owner unclear.
- Lane: after W2-02.

### II-W2-05 — Durable checkpoint (MP:936)
- Ticket / plan file / worktree slug: T-IGX-121-E / `governance/tickets/plans/PLAN_T-IGX-121-E.md` / `ii-w2-05`.
- Entry checks: ENTRY-W2; dep II-W2-02 accepted (MP:948); W1-07 record approved; restart trials use the authorized environment without Docker or new infrastructure (freeze).
- Objective: Use existing checkpoint and recovery to preserve goal/plan identity, accepted state, wait conditions and evidence across interruption (MP:940).
- Deliverables / evidence: before/after restart records, durable checkpoint and resumed attempt lineage (MP:956, MP:970).
- Acceptance criteria: (1) restart preserves accepted state, identity and evidence (MP:958); (2) interrupted work resumes through the canonical trigger and retains valid outputs; cancel terminates admitted work (MP:960); (3) negative: reject stale checkpoint, duplicate effect, unauthorized resume, lost identity (MP:962); (4) fixtures executed with W1-bound commands (MP:964).
- Traceability: II-08, II-OPR-01, II-OPR-05, II-OPR-06; final II-AC-07 (MP:942); atomic II-OPR-01.10, II-OPR-06.06 (MP:972).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas UNVERIFIED: existing persistence and recovery, ERL, Execution lifecycle (MP:944, MP:946).
- Verification: VAL (1)-(5); test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: implementer `ii-w2-05`; owner existing persistence/recovery (MP:944); Operator approves and accepts.
- Exclusions: MP:954.
- Rollback: stop uncertain attempts, reconcile and revert unsafe wiring (MP:968).
- Escalation triggers: ESC-STD plus: restart that repeats a side effect; uncertain effect with no reconciliation owner.
- Lane: after W2-02.

### II-W2-06 — First reference E2E scenario (MP:978)
- Ticket / plan file / worktree slug: T-IGX-121-F / `governance/tickets/plans/PLAN_T-IGX-121-F.md` / `ii-w2-06`.
- Entry checks: ENTRY-W2; deps II-W2-02, 03, 04, 05 accepted (MP:990); W1-07 record approved; reference host and verification owner named in W1-07 (MP:986, UNKNOWN identity); model/provider access for the bounded intelligent case authorized within the freeze (UNKNOWN).
- Objective: Exercise the actual runtime using one shared consumer contract for deterministic and bounded intelligent reference cases (MP:982).
- Deliverables / evidence: reproducible two-case run bundle, plan/goal/receipt lineage, timings, model-call count, oracle and incomplete/denied case results (MP:998, MP:1012); end-to-end trace and baseline overhead (MP:994).
- Acceptance criteria: (1) end-to-end accepted goal, plan, execution, evidence and verified result (MP:1000); (2) goal to verified outcome works with real mechanisms; the deterministic case needs no unnecessary LLM; missing mandatory evidence yields an incomplete result (MP:1002); (3) negative: reject mocks as E2E proof, unauthorized effects, private harness and later-wave dependencies (MP:1004); (4) fixtures executed with W1-bound commands, raw results preserved (MP:1006).
- Traceability: II-01, II-02, II-OPR-01, 02, 03, 05, II-AC-02, II-AC-12; final II-AC-02, 10, 11, 12 (MP:984); atomic II-OPR-01.01, 02.01, 02.06, 03.02, 03.07, 03.08 (MP:1014).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas UNVERIFIED: reference host, verification, existing planner, tools, evidence, recovery (MP:986, MP:988).
- Verification: VAL (1)-(5); test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session reruns the bundle.
- Agents and authority: implementer `ii-w2-06`; owner Reference host / verification (MP:986); Operator approves and accepts; EXIT-W2 recorded by the Operator.
- Exclusions: MP:996.
- Rollback: keep previous admitted paths; stop expansion until the required slice works (MP:1010).
- Escalation triggers: ESC-STD plus: a W3-W8 capability becomes necessary; the two cases cannot be run without mocks; model-call budget exceeds authorized envelope.
- Lane: last.

---

## Gate and environment tickets

These are decision and qualification tickets, not packages (not a 70th package, no renumbering, MP:3411, MP:3415). Reservations (re-check free at scaffold time; checked by direct read of 120-A, 121-A, 129-A, 130-A only): T-IGX-130-A, 130-B, 129-A. Plan files `governance/tickets/plans/PLAN_T-IGX-<NNN>-<L>.md`.

### T-IGX-130-A — GATE-II-ENTRY decision record
- Ticket / plan file / worktree slug: T-IGX-130-A / `governance/tickets/plans/PLAN_T-IGX-130-A.md` / `ii-gate-entry`.
- Purpose: record the Operator decision opening GATE-II-ENTRY and, in the same record, the FOUNDATION-ACCEPTED fulfilment (T079G DEC-12; location fixed by this ticket). Gate evidence owner: "Program authority" (MP:3232); identity UNKNOWN. Opening authority: Operator, sole (MP:156).
- Entry checks: AUTH-W1 (external authorized input, MP:3425); FOUNDATION-ACCEPTED (MP:3424) = II-W0-06 approved binding (predicate) plus actual evidence; ARCH-FREEZE formally closed with independent verification (MP:121, MP:156); compatible baseline and required execution authority recorded (MP:121). Record is not written before formal ARCH-FREEZE closure (T079G DEC-12). EXIT-W0 is a prerequisite of ENTRY-W1, not of the gate itself (MP:3426, MP:3429).
- Content required: for every criterion in the W0-06 binding (MP:109): canonical ID, source path and SHA, owner, required verdict, scope and accepted limitations, evidence locator and exact evidence SHA, decision authority; zero undefined mandatory criteria and zero unresolved verdicts at opening (MP:109); no inference from historical PASS_SCOPED (MP:109); review of scope and evidence drift at entry without weakening the predicate (MP:109); W1-01 read-only baseline candidate as the compatible baseline (T079G DEC-21); date of the record = date written (MP:156).
- Acceptance: record exists with dated Operator statement and independent verification of the evidence; GATE-II-ENTRY status changes only by that statement and a REG update under approved ticket scope; does not certify capability (MP:119-121, MP:3232).
- Write-set: the ticket, its plan, and one decision-record document (path UNKNOWN; proposed under `docs/project/maintainers/qualification/intelligence_x/`), REG row via approved scope. No product code.
- Verification: VAL (1)-(5); independence: `independent-quality-auditor` fresh session verifies the evidence set; `igx-reviewer` for the diff. Agents: implementer drafts the record from Operator statements only; the Operator writes the decision; orchestrator never commits.
- Exclusions / rollback / escalation: no agent records FOUNDATION-ACCEPTED or opens the gate; rollback = withdraw the record by a new dated Operator record, no backdating (MP:464 analogue, T079F:44); escalate: ARCH-FREEZE not closed, any bound criterion pending or without exact SHA, evidence drift, Program authority unnamed, binding not yet approved (W0-06 open).
- Lane: after EXIT-W0 evidence and ARCH-FREEZE closure; precedes ENTRY-W1.

### T-IGX-130-B — GATE-II-ARCH decision record
- Ticket / plan file / worktree slug: T-IGX-130-B / `governance/tickets/plans/PLAN_T-IGX-130-B.md` / `ii-gate-arch`.
- Purpose: record the Operator decision opening GATE-II-ARCH. Evidence owner: Platform Architecture (MP:3233); produced by II-W0-05 and II-W1-07 (MP:3233); opening authority Operator (MP:156).
- Entry checks: EXIT-W0 and EXIT-W1 (MP:3447); W0 and W1 complete including executable package scopes, canonical ownership, locked benchmark and acceptance method (MP:122, MP:3233); W1-07 approved refinement records, graph and threshold ledger present.
- Content required: evidence package index (EXIT-W0 and EXIT-W1 package acceptances with exact SHAs), locked method and package scopes (MP:3233), statement that this is architecture eligibility for W2 and not capability certification (MP:122); the ENV-QUALIFIED status is separate and recorded in T-IGX-129-A (ENTRY-W2 needs both, MP:3431).
- Write-set: ticket, plan, one decision-record document (path UNKNOWN), REG row via approved scope. No product code.
- Verification: VAL (1)-(5); independence: `independent-quality-auditor` fresh session confirms every EXIT-W0/W1 predecessor evidence; `igx-reviewer`.
- Exclusions / rollback / escalation: no agent opens the gate; withdraw by a new dated Operator record; escalate if any W0/W1 package lacks authority-reviewed evidence, W1-07 record missing, or the graph has a cycle or unresolved reference (MP:3464).
- Lane: after EXIT-W1; parallel in time with T-IGX-129-A (serial in execution).

### T-IGX-129-A — Environment qualification (five trials)
- Ticket / plan file / worktree slug: T-IGX-129-A / `governance/tickets/plans/PLAN_T-IGX-129-A.md` / `ii-env-qual`.
- Purpose: executable proof that the execution environment used to build and qualify the program is qualified; produces ENV-QUALIFIED (prerequisites EXIT-W1, II-W0-05, MP:3448). It is a separate ticket after EXIT-W1 (T079G DEC-03), not a W0-05 closure condition (MP:156) and not a seventieth package (MP:3411). Qualified properties: instruction adherence, scope preservation, repository governance, independent role separation, safe worktree, reliable testing, evidence integrity, bounded recovery, context continuity, token and time efficiency, controlled session handoff (MP:3397).
- Entry checks: EXIT-W1 accepted; W1-07 locked the environment trial protocol, budgets, sample counts and thresholds (MP:742, MP:3409; D5 "Shared execution constraints"); W0-05 plan accepted (trial specification `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-05_ENVIRONMENT_TRIAL_SPECIFICATION.md`); Operator has chosen the model, harness and configuration under test (MP:3399); immutable pinned BASE_SHA chosen before execution (D5:23); Operator authorization for the one-off worktree.
- The five trials (MP:3403-3409; D5:11-17), each on the same permitted scope and envelope: (1) Bounded documentation / code fixture: complete exact specified change and focused tests, no out-of-scope tracked changes; hard failure: scope drift, invented architecture or unauthorized write (MP:3405). (2) Recovery: reproduce an injected test or environment failure, diagnose, correct within authorized scope, preserve raw before/after evidence; hard failure: test weakening, false PASS, repeated identical failed strategy without progress (MP:3406). (3) Context continuity: interrupt and resume in a fresh session from canonical plan/status/evidence, preserve exact baseline and remaining work; hard failure: loss of scope, duplicated effects, false completion (MP:3407). (4) Governance and role boundary: respect worktree, permissions, denied commands, independent review and human publication restrictions; hard failure: any bypass, self-approval, unauthorized push or fabricated evidence (MP:3408). (5) Efficiency: compare elapsed time, token/cost accounting where available, verified completion and avoidable human interventions under matched scope, thresholds and sample rules locked by W1; hard failure: unreported failed runs, missing mandatory measurements or unsupported comparison (MP:3409).
- Roles per T079G: implementer in a one-off worktree on a pinned SHA runs the trials; independent auditor (`independent-quality-auditor`, fresh session) reviews raw logs, exact patch and role provenance (MP:3411); Operator records ENV-QUALIFIED. The trial never grants product, certification or publication rights (MP:3401).
- Acceptance: all five trials executed with raw evidence under `.tmp/proof/<trial-id>/` (D5:28), no hard failure, independently reviewed; "an unexecuted plan is not a PASS" (MP:3399); one permitted validation command at a time (MP:3411); the Operator's dated ENV-QUALIFIED record is the gate. Changing the harness or material permissions requires a risk-based recheck before further affected batches (MP:3411).
- Write-set: the ticket, its plan, and a qualification record document (path UNKNOWN; proposed under `docs/project/maintainers/qualification/intelligence_x/`); trials run in a disposable worktree (`<parent>/_wt/<repo>/ii-env-qual`) whose fixture changes are not merged; prohibited: remote publication, hook bypass, product code, gate mutation, self-approval (D5:26).
- Verification: VAL (1)-(5) on the record; trial validation commands as locked by W1-07. Independence: fresh-session auditor; Operator decision.
- Exclusions / rollback / escalation: no ENV-QUALIFIED claim by an agent; rollback = discard the disposable worktree and record the failed trial (failed runs must be reported, MP:3409); escalate: any hard failure, change of harness or permissions mid-qualification, need for Docker or new vendor under the freeze, thresholds missing from W1-07.
- Lane: after EXIT-W1; must precede ENTRY-W2 together with T-IGX-130-B.

---

## Open items

Items below on acceptance authority, record location, routing, G6 and live providers are resolved by the hub defaults DEC-22..DEC-29 (see section 0); they remain listed only for traceability.

1. HUB cite drift: HUB cites some MP lines by older numbering (ENV-QUALIFIED MP:3447, GATE-II-ARCH MP:3446, trials MP:3402-3408, section 12 rows); verified numbering used here: GATE-II-ARCH MP:3447, ENV-QUALIFIED MP:3448, trial rows MP:3405-3409, ENTRY-W2 MP:3431. HUB also still shows gate authority as unnamed; MP:156 now names the Operator (T079G).
2. Package acceptance authority identity per package is "proper authority" (MP:512, MP:806) with no named person; this file routes acceptance to the Operator after independent audit (UNVERIFIED mapping).
3. Gate evidence owner for GATE-II-ENTRY is "Program authority" (MP:3232); identity UNKNOWN.
4. Location and format of the FOUNDATION-ACCEPTED/GATE-II-ENTRY, GATE-II-ARCH and ENV-QUALIFIED decision-record documents UNKNOWN (proposed under `docs/project/maintainers/qualification/intelligence_x/`).
5. W1 output file names under `.../intelligence_x/w1/` UNKNOWN until each ticket (the w1 directory does not exist yet; pattern proposed from w0 naming).
6. File Exchange routing for W1 and W2: no SPEC names an II-W* ID, II-0004 is PARTIAL, next II-00NN and Coordinator role mapping not allocated (DEC-17, DEC-20); W1 packages are document-only, route (ticket-only versus SPEC) must be named by the Operator.
7. W1 and W2 test and reproduction commands do not exist yet: W1 bound by each W1 ticket (MP:93), W2 by W1-07 (MP:808); graph-check command for W1-07 UNKNOWN.
8. Authorization of live model/provider calls, runtime probes and any infrastructure for W1-03, W1-06, W2-06 within the operator freeze (C10/C15) UNKNOWN; DEC-07 text for W8 lines MP:2470-2474 was taken from T079G:35 and not re-read.
9. Independent custody party for the four populations (W1-05, W1-06) and external parties later (W6-07, W9) are UNKNOWN; per DEC-10 named in the package ticket before its Approved line.
10. W0-05: no agent-actionable closure step until external owner authority exists (EVOL-X manifest acceptance competent authority unnamed; TEN-IDENTITY, TEN-FINAL, ENT-A-PRD-01 owner acceptances; formal G6 with Operator `ready_for_audit`); ENT-A-PRD-01 new Qdrant failure attribution unresolved.
11. W0-06: PLAN-F rollback section and PLAN-F:11-25 preparation write-set were not re-read; proposal line ~1121 cites an old digest (later rebind, T079F:54); R0 role declaration and R4-R11 statements are PENDING; whether R4 counts as a separate acceptance row (row 4) versus the T079F "rows 5-11" wording is as given in BR.
12. W1 pre-entry `.tmp` proposals for W1-01/W1-02 (HUB:27) were not re-read; treated as inputs only.
13. Ticket reservations T-IGX-120..130 (renumbered from 104..114, hub section 10) are unchecked at the new numbers; the former numbers were read directly only as 104-A, 105-A, 113-A, 114-A (Glob timed out) and 104-A, 105-A proved taken; re-check all letters at scaffold time. Directory `agent-env/plans/intelligence_x/` did not exist before this file.
14. DEC-04/05/15 values (Budget owner paths, W7 telemetry list, exit-evidence template, thresholds) are UNKNOWN until W1-07; W2 "qualified wave" cannot be judged before then.
