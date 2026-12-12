# INTELLIGENCE-X W6-W9 — launch-ready package plans

Status: DRAFT orchestration aid; MP wins on conflict. Not a ticket, approves nothing, opens no gate, adds no scope.

Sources: MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (all MP cites verified by reading on 2026-12-04); hub = `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md`; FX = `coordination/README.md`; Operator decisions = `governance/tickets/T-IGX-079-G.md` (DEC-01/02/03/07/12/21) and the hub section 8 defaults (DEC-04..DEC-18) adopted by the orchestrator. Packages written here: 30 (W6 8, W7 6, W8 8, W9 8) plus the Gate tickets section.

MP block layout used for cites (verified uniform for all 30 packages): heading h; refs h+6; owner h+8; deps h+12; scope h+16; exclusions h+18; outputs h+20; acceptance h+22..h+28 (original, positive, negative, qualification oracle); risk/rollback h+32; evidence h+34; atomic obligations h+36; closure prerequisites h+38; W1 refinement h+40. Section 12 procedural table is at MP:3421-3456 (rows: ENTRY-W6 3439, EXIT-W6 3440, ENTRY-W7 3441, EXIT-W7 3442, ENTRY-W8 3443, EXIT-W8 3444, ENTRY-W9 3445, EXIT-W9 3446, GATE-II-ADAPTIVE 3450, GATE-II-ENTERPRISE 3451, AC-01..13-ACCEPTED 3452, AC-14-INDEPENDENT 3453, GATE-DECISION 3454, GATE-INTELLIGENCE-CONSUME 3455, AC-14-RECORD 3456); the closure-order paragraph is MP:3458 (the brief and hub cite 3457 and 3438-3455; see Open items 1).

## Conventions (apply to every package below)

**Hub defaults DEC-22..DEC-29 (HUB section 8) supersede any contrary wording in this file:** DEC-22 package acceptance = Operator after independent audit; DEC-23 gate/ENV records under `docs/project/maintainers/qualification/intelligence_x/gates/`; DEC-24 W1 ticket-only, W2+ product paths need a SPEC with independent-pass:pre; DEC-25 G6 or `independent-quality-auditor` (fresh session) required for T-IGX-129-A and every T-IGX-130-*; DEC-26 130-F = Operator decision record, W9-08 publishes the gate record and completes AC-14; DEC-27 MP section 8 rows govern AC attribution; DEC-28 GATE-II-ENTERPRISE uses W8-side AC-10 evidence, W9-04 completes AC-10; DEC-29 live calls only via existing configured providers, budget in the ticket. Where a package below says "proper authority", "UNKNOWN" record path or "see Open items" for these topics, the matching default applies.

- **EC (entry common):** (a) wave entry recorded open; (b) ticket scaffolded from the reserved number, plan file written, plan digest recorded and the Operator `Approved` line present (CONDITIONAL is not Approved; hub section 4 steps 1-3); (c) W1-07 acceptance recorded (DEC-13) and its refinement record for this package (owner paths, reuse disposition, prerequisites, write-set, tests, thresholds, approval route, rollback; MP h+40) exists; (d) ENV-QUALIFIED recorded by the Operator (separate ticket T-IGX-129-A, after EXIT-W1); (e) sources and evidence re-pinned and scope, risk, tests, rollback, authority validated, no unresolved mandatory prerequisite (MP:80); (f) explicit package dependencies accepted with actual evidence and authority (MP closure field h+38; the containing wave exit gate is not an input); (g) at most one active implementation SPEC per roadmap (FX:16), one `uv`/pytest run at a time.
- **VAL (ticket validators):** `uv run python scripts/governance/plan_digest.py <plan file>`; `uv run python scripts/governance/verify_plan_approval.py`; `uv run python scripts/governance/verify_ticket_lifecycle.py`; `uv run python -m scripts.governance.igx_gov ticket`. All four scripts exist under `scripts/governance/` (verified by listing); exact arguments of the second and third are UNVERIFIED and must be read from the scripts at ticket time.
- **Test command (W2+):** bound by the W1-07 refinement record; MP names only "W1-bound commands and oracles" (qualification field h+28) and "existing EVOL-X/ENT-AUDIT-X rules" for regression (h+30). UNKNOWN until W1-07.
- **Roles:** orchestrator scaffolds the ticket and routes (never commits); `igx-architect` writes the plan; implementer = `igx-implementer` in worktree `<parent>/_wt/<repo>/<slug>` (commits only on its worktree branch, `Ref: governance/tickets/T-IGX-<NNN>-<L>.md`); reviewer = `igx-reviewer` (read-only diff review, not G6); independence = `independent-quality-auditor` in a fresh session (DEC-10), never in the implementer chat; G6 applicability UNKNOWN (G6 is not referenced in MP:1860-3464). Push, PR, merge and gate opening are human (Operator).
- **Standard escalation triggers (every package):** entry or dependency not accepted; W1-07 record missing or silent on a needed path/test; need to write outside the bound write-set; plan, rules and code contradict; unplanned architecture, competing owner/runtime or frozen-contract change (MP exclusions h+18); scope/cost/reversibility decision; forbidden action (push, merge, gate opening, freeze lift); missing access or independent party. Package-specific triggers are added per package.
- **Write-set rule (W2+):** "Bound by W1-07 refinement record for this package"; candidate owner areas below come only from MP owner/supporting fields and are UNVERIFIED (no path is invented).
- **Gate ownership (T-IGX-079-G DEC-01):** the Operator is the sole opening authority of every GATE-II-*; the MP section 8 owner is the gate evidence owner who assembles and attests the evidence (MP:156; T-IGX-079-G:31). GATE-INTELLIGENCE-CONSUME is "Operator / authorized certifier" (MP:3237).

## W6 — Recovery and verification (8 packages)

- **Entry:** ENTRY-W6 = EXIT-W5 (MP:3439). MP:151 words it "qualified W5 and relevant earlier mechanisms"; DEC-06 default: use MP:3439 and list any extra earlier mechanisms explicitly in each W6 ticket (none are named in MP; UNKNOWN). ENTRY-W6 is not a gate and has no decision ticket; the upstream GATE-II-CORE record is T-IGX-130-C (ENTRY-W5, outside this file).
- **Exit:** EXIT-W6 = W6-01..08 (MP:3440). It feeds ENTRY-W7 (MP:3441) and GATE-II-ADAPTIVE together with EXIT-W5 and EXIT-W7 (MP:3450); decision ticket T-IGX-130-D (see Gate tickets).
- **Wave-level preconditions:** EC; minimum availability for W6 established in W1: typed ERL/Self-Healing failure paths, effect reconciliation and Decision Verification (MP:88); W1-07 must name which W6 outputs form the "required telemetry" for W7 (DEC-05); canonical Budget owner paths bound by W1-07 (DEC-04).
- **Execution order (serial; one SPEC at a time):** W6-01 -> W6-02 -> W6-03 -> W6-04 -> W6-05 -> W6-06 -> W6-07 -> W6-08. Logical constraints only: 03, 04, 05, 06, 08 are order-independent once their deps hold (04 also needs W3-04; 05 and 06 need only 01; 07 needs W6-06 and W4-05; 08 needs 02); the MP structural path is 01 -> 02 -> 03 (MP:3462). Physical order is serial.
- **Wave exit evidence checklist:**
  - [ ] Eight package acceptance records (ticket REPORT, review, independent audit) with exact source SHA.
  - [ ] II-AC-07 evidence set complete for W6-01..08 (MP:3244) incl. mandatory sub-obligations listed there.
  - [ ] Integrated wave evidence per the W1-07 exit-evidence template and thresholds (DEC-15; "integrated wave evidence" MP:156).
  - [ ] Named W6 telemetry outputs listed for ENTRY-W7 (DEC-05).
  - [ ] Register rows `II-W6-*` updated only under an approved ticket scope.
  - [ ] EXIT-W6 recorded; no wave exit gate used as a package input (MP:156).

### II-W6-01 — Common obstacle classification (MP:1860)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-125-A.md` / `governance/tickets/plans/PLAN_T-IGX-125-A.md` / `ii-w6-01` (reservation free at 2026-12-04; re-check at scaffold).
- **Entry checks:** EC; ENTRY-W6 (MP:3439); explicit deps II-W5-01..07 (MP:1872); extra: closure text "qualified W5 and applicable earlier mechanisms" (MP:1898) - list the applicable mechanisms in the ticket (DEC-06); W1 verified ERL, Self-Healing, Decision Verification and canonical lifecycle paths (MP:1874).
- **Objective:** Map all II-OPR-06 failure classes to typed existing owner signals (MP:1864); distinguish uncertainty, transient and terminal outcomes (MP:1876).
- **Deliverables / evidence:** Failure taxonomy crosswalk, fault fixtures and classification traces (MP:1880); evidence record with exact reviewed source/candidate identity, procedure, result, limitations (MP:1894).
- **Acceptance criteria:** (1) Map existing typed failures; distinguish unknown effects (MP:1882). (2) Every injected failure has correct owner, recoverability and uncertainty disposition (MP:1884). (3) Negative: reject classifying an unknown effect as safe retry, and a policy denial as a transient fault (MP:1886). (4) Positive and negative fixtures run with W1-bound commands and oracles, raw results preserved (MP:1888).
- **Traceability:** II-08, II-OPR-05, II-OPR-06, II-AC-07 (MP:1866); atomic II-OPR-05.05 (MP:1896); AC-07 row MP:3244.
- **Write-set:** Bound by W1-07 refinement record for this package (MP:1900). Candidate owner areas (UNVERIFIED): Execution, ERL, Self-Healing, tools, diagnostics (MP:1868-1870).
- **Verification:** VAL; test command bound by W1-07 (positive/negative fault fixtures); regression ERL, Self-Healing, tools, diagnostics, Execution (MP:1890); independence: `igx-reviewer` diff review, then `independent-quality-auditor` fresh session.
- **Agents and authority:** implementer `igx-implementer`; reviewer `igx-reviewer`; auditor `independent-quality-auditor`; acceptance by "proper authority" (MP:1898, unnamed, name it in the ticket; owner per MP:1868 is Execution / ERL / Self-Healing); Operator gives the Approved line; gate opening not applicable here.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:1878 (no competing owner/runtime, unauthorized side effect, unapproved frozen-contract change, premature certification); rollback: default to safe typed stop and revert the mapping (MP:1892); extra trigger: a failure class with no existing typed owner signal (would need a new owner; MP:1874 "no new owner by default"); lane: first, alone.

### II-W6-02 — Recovery strategy selection (MP:1902)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-125-B.md` / `governance/tickets/plans/PLAN_T-IGX-125-B.md` / `ii-w6-02`.
- **Entry checks:** EC; ENTRY-W6; dep II-W6-01 (MP:1914); same applicable-mechanism list (MP:1940).
- **Objective:** Select authorized recovery strategies by failure class, remaining budget, effect uncertainty and prerequisites (MP:1906, 1918).
- **Deliverables / evidence:** Recovery decision records, candidate alternatives, reconciliation receipts and denied cases (MP:1922, 1936).
- **Acceptance criteria:** (1) Authorized alternatives selected; denial stays denied (MP:1924). (2) Permitted recoverable obstacle resolved; uncertain effects reconciled before any new effect (MP:1926). (3) Negative: reject privilege laundering, identical retry amplification and compensation without authority (MP:1928). (4) Fixtures run with W1-bound commands and oracles (MP:1930).
- **Traceability:** II-08, II-OPR-05, II-OPR-06, II-AC-07, II-INV-08, II-OPR-04 (MP:1908); atomic II-OPR-04.13, II-OPR-06.10 (MP:1938); AC-07 row MP:3244.
- **Write-set:** Bound by W1-07 refinement record (MP:1942). Candidate owner areas (UNVERIFIED): Recovery, Self-Healing, ERL, Governance, Execution (MP:1910-1912).
- **Verification:** VAL; test command bound by W1-07; regression ERL, Self-Healing, Governance, Execution (MP:1932); independence as W6-01.
- **Agents and authority:** as W6-01; owner Recovery / Self-Healing (MP:1910); acceptor "proper authority" (name in ticket).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:1920; rollback: stop, reconcile and withdraw the unsafe strategy (MP:1934); extra trigger: any compensation or retry path that needs authority not present in Governance records; lane: then 05, 06 (logical).

### II-W6-03 — Local work correction (MP:1944)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-125-C.md` / `governance/tickets/plans/PLAN_T-IGX-125-C.md` / `ii-w6-03`.
- **Entry checks:** EC; ENTRY-W6; dep II-W6-02 (MP:1956); UER and Reliability retry identity contracts are named supporting contracts (MP:1954) - W1-07 must bind their paths.
- **Objective:** Repair a failed local step while retaining unaffected accepted outputs and effect history (MP:1948, 1960).
- **Deliverables / evidence:** Before/after task evidence, unaffected artifact identities, local retry metadata/events or execution retry generation receipts with preserved Task/Run/Attempt/Execution identity; before/after identity tuples, retry metadata, effect reconciliation, unchanged unaffected artifacts; whole-Run retry contrast under authorized policy (MP:1964, 1978).
- **Acceptance criteria:** (1) Repair a failed step without repeating unrelated work (MP:1966). (2) Recoverable step corrected without rerunning independent verified work; unchanged Task/Run/Attempt/Execution IDs and retained unaffected work; record local retry metadata or execution retry generation (MP:1968). (3) Negative: reject reuse of invalidated output, re-execution of a settled side effect, minting a new AttemptId or ExecutionId for a local retry, duplicate unaffected work, repetition of uncertain effects without reconciliation (MP:1970). (4) Local provider/tool/step or same-logical-Execution retry preserves canonical identity; whole-Run retry alone creates a new Attempt and new Execution instances under UER policy; pause/resume and redelivery preserve identity (MP:1960). (5) Fixtures with W1-bound commands and oracles (MP:1972).
- **Traceability:** II-08, II-OPR-05, II-OPR-06, II-AC-07 (MP:1950); atomic: none direct ("No direct II-OPR sub-obligation", MP:1980); AC-07 row MP:3244.
- **Write-set:** Bound by W1-07 refinement record (MP:1984). Candidate owner areas (UNVERIFIED): UAEP, Execution, verification, persistence, UER and Reliability retry contracts (MP:1952-1954).
- **Verification:** VAL; test command bound by W1-07; regression UAEP, Execution, verification, persistence (MP:1974); independence as W6-01.
- **Agents and authority:** as W6-01; owner UAEP / Execution (MP:1952); whole-Run retry contrast needs an "authorized policy" (MP:1964) - the authorizing party is UNKNOWN, name it in the ticket.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:1962; rollback: restore prior valid artifacts and reconcile attempts (MP:1976); extra trigger: any change to frozen identity contracts (Task/Run/Attempt/Execution) or UER policy; lane: with 04, 08 (logical).

### II-W6-04 — Global strategy revision (MP:1986)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-125-D.md` / `governance/tickets/plans/PLAN_T-IGX-125-D.md` / `ii-w6-04`.
- **Entry checks:** EC; ENTRY-W6; deps II-W3-04, II-W6-02 (MP:1998), cross-wave edge from W3-04 (accepted revision semantics); supporting contracts "W3 revision contracts" (MP:1996).
- **Objective:** Revise global strategy when a design assumption fails, using accepted plan revision semantics and evidence invalidation (MP:1990, 2002).
- **Deliverables / evidence:** Original assumption, revised graph, dependency and authority checks, oracle results (MP:2006, 2020).
- **Acceptance criteria:** (1) Replan after design defect; invalidate affected evidence (MP:2008). (2) New strategy resolves the original goal, preserves unaffected work and re-verifies invalidated evidence (MP:2010). (3) Negative: reject changing the business objective, bypassing admission, or stale revision overwrite (MP:2012). (4) Fixtures with W1-bound commands and oracles (MP:2014).
- **Traceability:** II-08, II-OPR-05, II-OPR-06, II-AC-07 (MP:1992); atomic: none direct (MP:2022); AC-07 row MP:3244.
- **Write-set:** Bound by W1-07 refinement record (MP:2026). Candidate owner areas (UNVERIFIED): Cognition, Orchestration, W3 revision contracts (MP:1994-1996).
- **Verification:** VAL; test command bound by W1-07; regression Cognition, Orchestration, W3 revision contracts (MP:2016); independence as W6-01.
- **Agents and authority:** as W6-01; owner Cognition / Orchestration (MP:1994).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2004; rollback: settle affected nodes, retain the prior accepted revision where safe (MP:2018); extra trigger: W3-04 acceptance evidence not matching the revision contract used; lane: with 03, 08 (logical).

### II-W6-05 — Independent branch continuation (MP:2028)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-125-E.md` / `governance/tickets/plans/PLAN_T-IGX-125-E.md` / `ii-w6-05`.
- **Entry checks:** EC; ENTRY-W6; dep II-W6-01 (MP:2040); W4 parallelism is a supporting mechanism (MP:2038), W4-07 accepted before ENTRY-W5 via GATE-II-CORE.
- **Objective:** Continue eligible independent work during local obstruction (MP:2032); represent wait/dependency, deadline and cancellation in the canonical lifecycle (MP:2044).
- **Deliverables / evidence:** Faulted branch trace with independent completions and blocked dependent nodes (MP:2048, 2062).
- **Acceptance criteria:** (1) A local blocker does not stop eligible independent tasks (MP:2050). (2) Independent branches progress within budget; dependent work resumes only after a valid prerequisite (MP:2052). (3) Negative: reject a fail-fast blanket stop where safe independent work exists, and execution before prerequisites (MP:2054). (4) Fixtures with W1-bound commands and oracles (MP:2056).
- **Traceability:** II-08, II-OPR-05, II-OPR-06, II-AC-07 (MP:2034); atomic: none direct (MP:2064); AC-07 row MP:3244.
- **Write-set:** Bound by W1-07 refinement record (MP:2068). Candidate owner areas (UNVERIFIED): Nexus, Execution, W4 parallelism (MP:2036-2038).
- **Verification:** VAL; test command bound by W1-07; regression Nexus, Execution, W4 parallelism (MP:2058); independence as W6-01.
- **Agents and authority:** as W6-01; owner Nexus / Execution (MP:2036).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2046; rollback: preserve an explicit incomplete outcome and stop unsafe scheduling (MP:2060); extra trigger: a scheduling change that alters W4-07 parallelism limits or the canonical Budget; lane: with 02, 06 (logical).

### II-W6-06 — Goal completeness verification (MP:2070)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-125-F.md` / `governance/tickets/plans/PLAN_T-IGX-125-F.md` / `ii-w6-06`.
- **Entry checks:** EC; ENTRY-W6; dep II-W6-01 (MP:2082); domain owner for product-domain criteria must be named in the ticket (MP:2078).
- **Objective:** Evaluate completeness of the accepted goal by criterion, artifact validity, domain oracle and current plan revision (MP:2074, 2086).
- **Deliverables / evidence:** Criterion-to-evidence matrix with pass/fail/incomplete and provenance (MP:2090, 2104).
- **Acceptance criteria:** (1) All required criteria mapped to valid current evidence (MP:2092). (2) Every mandatory criterion is supported by current valid evidence before success (MP:2094). (3) Negative: reject stale, missing, fabricated or incompatible evidence and weakened acceptance criteria (MP:2096). (4) Fixtures with W1-bound commands and oracles (MP:2098).
- **Traceability:** II-09, II-OPR-05, II-OPR-06, II-AC-07, II-OPR-01; final acceptance II-AC-02, II-AC-07, II-AC-12 (MP:2076); atomic II-OPR-01.02, II-OPR-01.11 (MP:2106); AC-07 row MP:3244 (the AC-02 and AC-12 rows at MP:3239 and MP:3249 do not list W6-06; see Open items 2). Reference family REF-II-03 lists W6-06 (MP:3228).
- **Write-set:** Bound by W1-07 refinement record (MP:2110). Candidate owner areas (UNVERIFIED): Decision Verification, proof receipts, product-domain criteria (MP:2078-2080).
- **Verification:** VAL; test command bound by W1-07; regression Decision Verification, proof receipts, product-domain criteria (MP:2100); independence as W6-01.
- **Agents and authority:** as W6-01; owner Decision Verification / domain owner (MP:2078); acceptor includes the domain owner for domain criteria (identity UNKNOWN).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2088; rollback: invalidate the incorrect verdict, preserve raw facts and reverify (MP:2102); extra trigger: any weakening of acceptance criteria to obtain a pass; lane: with 02, 05 (logical).

### II-W6-07 — Independent outcome evaluation (MP:2112)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-125-G.md` / `governance/tickets/plans/PLAN_T-IGX-125-G.md` / `ii-w6-07`.
- **Entry checks:** EC; ENTRY-W6; deps II-W4-05, II-W6-06 (MP:2124), cross-wave edge from W4-05; independent evaluator identity and the blind-rubric adjudicator named in the ticket before its Approved line (DEC-10; MP leaves them unnamed).
- **Objective:** Use an independent evaluator strategy and deterministic checks where feasible, with blind rubric and adjudication (MP:2116, 2128).
- **Deliverables / evidence:** Positive and deceptive-output trials, evaluator identities, disagreements and oracle verdicts (MP:2132, 2146).
- **Acceptance criteria:** (1) False-positive success and fabricated evidence refused (MP:2134). (2) Plausible false success rejected; independent result assessment separated from executor and from formal certification (MP:2136). (3) Negative: reject executor self-assessment as proof, evaluator authority grants and fabricated receipts (MP:2138). (4) Fixtures with W1-bound commands and oracles (MP:2140).
- **Traceability:** II-09, II-OPR-05, II-OPR-06, II-AC-07, II-INV-07 (MP:2118); atomic: none direct (MP:2148); AC-07 row MP:3244.
- **Write-set:** Bound by W1-07 refinement record (MP:2152). Candidate owner areas (UNVERIFIED): Verification, Decision Verification, Decision Deliberation, evaluation controls (MP:2120-2122).
- **Verification:** VAL; test command bound by W1-07; regression Decision Verification, Decision Deliberation, evaluation controls (MP:2142); independence: the package itself is an independence control, so the evaluator must not be the implementer or the executor under test; `igx-reviewer` plus `independent-quality-auditor` fresh session; mapping of the evaluator to repo roles UNKNOWN (DEC-10).
- **Agents and authority:** implementer builds evaluator wiring only; evaluator profile revocable (MP:2144); acceptor "proper authority" (name in ticket); owner Verification (MP:2120).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2130 (including premature certification: this package does not certify); rollback: revoke the evaluator profile and independently replay (MP:2144); extra trigger: an evaluator that would grant authority or share context with the executor; lane: after 06.

### II-W6-08 — Controlled stop and escalation (MP:2154)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-125-H.md` / `governance/tickets/plans/PLAN_T-IGX-125-H.md` / `ii-w6-08`.
- **Entry checks:** EC; ENTRY-W6; dep II-W6-02 (MP:2166); Diagnostics and ERI are read-only interpretation only (MP:2164, 2170); this is the last W6 package whose acceptance completes the W6 producer set for GATE-II-ADAPTIVE (MP:3235).
- **Objective:** Implement explicit bounded stop, wait, cancellation and reserved escalation using canonical owners (MP:2158); expose genuine blockers (MP:2170).
- **Deliverables / evidence:** Terminal/wait disposition traces, reason, budget, resume trigger and authority evidence; diagnostic reconstruction trace, read-only boundary checks and unsupported-mode limitations (MP:2174, 2188).
- **Acceptance criteria:** (1) Genuine exhaustion, cancellation, wait and reserved decision paths reconstructable (MP:2176). (2) Correct safe stop for an impossible/denied/exhausted goal, feasible authorized alternatives attempted first; reconstruct causal chain, cause and disposition from canonical evidence; declare unsupported replay (MP:2178). (3) Negative: reject indefinite wait without trigger/deadline, budget reset, false success on escalation; reject replay that changes lifecycle or grants authority (MP:2180). (4) Fixtures with W1-bound commands and oracles (MP:2182).
- **Traceability:** II-08, II-OPR-05, II-OPR-06, II-AC-07 (MP:2160); atomic II-OPR-05.10 (MP:2190); AC-07 row MP:3244.
- **Write-set:** Bound by W1-07 refinement record (MP:2194). Candidate owner areas (UNVERIFIED): Execution lifecycle, Governance, recovery, AW, Diagnostics, ERI (MP:2162-2164).
- **Verification:** VAL; test command bound by W1-07; regression Execution lifecycle, Governance, recovery, AW (MP:2184); independence as W6-01.
- **Agents and authority:** as W6-01; owner Execution / Governance (MP:2162); reserved escalation goes to the Operator (implied by "reserved" decision paths; the receiving authority is not named in MP, UNKNOWN).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2172; rollback: preserve checkpoints and use authorized resume only (MP:2186); extra trigger: any path that would reset a budget or use replay as execution control; lane: with 03, 04 (logical).

## W7 — Adaptation (6 packages)

- **Entry:** ENTRY-W7 = EXIT-W6 (MP:3441). MP:152 adds "required telemetry" (unnamed, no producing package); DEC-05 default: telemetry means the named W6 outputs that W1-07 lists; W7-01 entry checks verify those outputs exist (MP:152; hub DEC-05). ENTRY-W7 is not a gate and has no decision ticket.
- **Exit:** EXIT-W7 = W7-01..06 (MP:3442). Feeds GATE-II-ADAPTIVE with EXIT-W5 and EXIT-W6 (MP:3450); decision ticket T-IGX-130-D.
- **Wave-level preconditions:** EC; minimum availability for W7 established in W1: AHI proposal/approval/version, Memory, telemetry and experiment mechanisms (MP:89); the held-out population custody and final-population isolation rules of MP section 9 bound by W1-05 and locked by W1-07 (MP:3362-3364; DEC-18); AHI is governed configuration adaptation, not training or autonomous production promotion (historical input II-AUD-04, MP:3255, must be replayed by W1-02 before relying on it).
- **Execution order (serial):** W7-01 -> W7-02 -> W7-03 -> W7-04 -> W7-05 -> W7-06. Logical constraints: 02, 04, 05 need only 01; 03 needs 02; 06 needs 04 and 05 (MP:2418). MP structural path 01 -> 02 -> 03 (MP:3462).
- **Wave exit evidence checklist:**
  - [ ] Six package acceptance records with exact source SHA.
  - [ ] II-AC-08 evidence set complete for W7-01..06 (MP:3245) incl. mandatory sub-obligations II-OPR-02.05, 07.05, 07.06, 07.07.
  - [ ] Evidence that no final W9 task-level feedback entered experience, tuning or adaptation (MP:2308, 2434; MP:3364).
  - [ ] Integrated wave evidence per W1-07 template and thresholds (DEC-15).
  - [ ] Register rows `II-W7-*` updated only under an approved ticket scope.
  - [ ] EXIT-W7 recorded.

### II-W7-01 — Feed verified outcomes into AHI (MP:2196)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-126-A.md` / `governance/tickets/plans/PLAN_T-IGX-126-A.md` / `ii-w7-01`.
- **Entry checks:** EC; ENTRY-W7 (MP:3441); deps II-W6-01..08 (MP:2208), read as package edges only (DEC-16); extra: "required telemetry" outputs named by W1-07 exist (DEC-05).
- **Objective:** Feed verified scoped outcomes and canonical telemetry into AHI proposal inputs without new evidence authority (MP:2200, 2212).
- **Deliverables / evidence:** Signal mapping, provenance, scope and accepted/rejected input examples (MP:2216, 2230).
- **Acceptance criteria:** (1) Scoped canonical signals and outcome references (MP:2218). (2) Verified facts become advisory adaptation evidence, no direct runtime change (MP:2220). (3) Negative: reject an unverified outcome, a cross-tenant signal, or an event used as promotion permission (MP:2222). (4) Fixtures with W1-bound commands and oracles (MP:2224).
- **Traceability:** II-10, II-OPR-07, II-AC-08 (MP:2202); atomic: none direct (MP:2232); AC-08 row MP:3245.
- **Write-set:** Bound by W1-07 refinement record (MP:2236). Candidate owner areas (UNVERIFIED): AHI, ERI, proof receipts, Observability (MP:2204-2206).
- **Verification:** VAL; test command bound by W1-07; regression AHI, ERI, proof receipts, Observability (MP:2226); independence: `igx-reviewer`, then `independent-quality-auditor` fresh session.
- **Agents and authority:** implementer `igx-implementer`; owner AHI / evidence (MP:2204); acceptor "proper authority" (MP:2234, unnamed); Operator Approved line.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2214; rollback: disconnect the unqualified feed and retain raw evidence (MP:2228); extra trigger: any feed path that grants new evidence authority or reaches production directly; lane: first.

### II-W7-02 — Identify successful strategy patterns (MP:2238)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-126-B.md` / `governance/tickets/plans/PLAN_T-IGX-126-B.md` / `ii-w7-02`.
- **Entry checks:** EC; ENTRY-W7; dep II-W7-01 (MP:2250).
- **Objective:** Derive successful strategy patterns from validated outcomes with conditions, failure modes, provenance and retention (MP:2242, 2254).
- **Deliverables / evidence:** Pattern records and validation trials with counterexamples (MP:2258, 2272).
- **Acceptance criteria:** (1) Validated patterns and conditions, no competing store (MP:2260). (2) A pattern predicts the applicable strategy within declared conditions, stored by the existing owner (MP:2262). (3) Negative: reject unsupported generalization, duplicate store and secret retention (MP:2264). (4) Fixtures with W1-bound commands and oracles (MP:2266).
- **Traceability:** II-11, II-OPR-07, II-AC-08 (MP:2244); atomic: none direct (MP:2274); AC-08 row MP:3245.
- **Write-set:** Bound by W1-07 refinement record (MP:2278). Candidate owner areas (UNVERIFIED): AHI, Self-Healing, Memory (MP:2246-2248).
- **Verification:** VAL; test command bound by W1-07; regression AHI, Self-Healing, Memory (MP:2268); independence as W7-01.
- **Agents and authority:** as W7-01; owner AHI / Self-Healing (MP:2246).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2256; rollback: revoke suspect pattern versions, preserve evidence (MP:2270); extra trigger: any pattern store outside the existing owner; lane: with 04, 05 (logical).

### II-W7-03 — Experience reuse in future executions (MP:2280)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-126-C.md` / `governance/tickets/plans/PLAN_T-IGX-126-C.md` / `ii-w7-03`.
- **Entry checks:** EC; ENTRY-W7; dep II-W7-02 (MP:2292); extra: population custody and final-population isolation bound in W1-05 and locked in W1-07 (MP:3362-3364; DEC-18); held-out custody holder named in the ticket (MP section 9 gives the custody principle only).
- **Objective:** Retrieve scoped validated experience for future planning (MP:2284); compare enabled/disabled arms with fresh tasks (MP:2296).
- **Deliverables / evidence:** Randomized comparable trials, retrieval provenance, quality/cost and freshness measurements (MP:2300, 2314).
- **Acceptance criteria:** (1) Relevant retrieval with freshness, provenance and isolation (MP:2302). (2) Relevant experience measurably improves declared outcomes without leakage or authority transfer (MP:2304). (3) Negative: reject stale or poisoned experience, cross-tenant retrieval and held-out contamination (MP:2306). (4) Verify MP section 9 final-population isolation from experience, tuning and adaptation; no final W9 task-level feedback (MP:2308). (5) Fixtures with W1-bound commands and oracles (MP:2308).
- **Traceability:** II-11, II-OPR-07, II-AC-08, II-INV-10, II-OPR-06; final acceptance II-AC-08, II-AC-09 (MP:2286); atomic II-OPR-06.16, II-OPR-07.06 (MP:2316); AC-08 row MP:3245 (AC-09 row MP:3246 does not list W7-03; see Open items 2); reference family REF-II-06 lists W7-03 (MP:3231).
- **Write-set:** Bound by W1-07 refinement record (MP:2320). Candidate owner areas (UNVERIFIED): Memory, Cognition, AHI, retention rules (MP:2288-2290).
- **Verification:** VAL; test command bound by W1-07; regression Memory, Cognition, AHI, retention rules (MP:2310); independence: `igx-reviewer`, `independent-quality-auditor`; held-out custody and any reveal belong to the independent custody party, not the implementer (MP:3364).
- **Agents and authority:** as W7-01; owner Memory / Cognition (MP:2288); authority: held-out custody per MP section 9 (party UNKNOWN until W1-05).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2298; rollback: disable the affected retrieval profile and purge per policy (MP:2312); extra trigger: any suspicion of final-population leak or overlap (leak means preserve failure, stop the claim, require reseal and matched rerun, MP:3364); lane: with 04, 05 (logical).

### II-W7-04 — Model/tool optimization recommendations (MP:2322)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-126-D.md` / `governance/tickets/plans/PLAN_T-IGX-126-D.md` / `ii-w7-04`.
- **Entry checks:** EC; ENTRY-W7; dep II-W7-01 (MP:2334); matched-condition comparison needs W1 locked quality and policy limits (MP:2346).
- **Objective:** Recommend model/tool strategy changes from verified metrics (MP:2326); compare quality and full cost under matched conditions (MP:2338).
- **Deliverables / evidence:** Versioned proposals and independent recommendation evaluation including failures (MP:2342, 2356).
- **Acceptance criteria:** (1) Measurable recommendation quality and cost/benefit (MP:2344). (2) A recommendation offers measured benefit within locked quality and policy limits (MP:2346). (3) Negative: reject an unqualified provider, cost-only optimization and direct production changes (MP:2348). (4) Fixtures with W1-bound commands and oracles (MP:2350).
- **Traceability:** II-10, II-OPR-02, II-OPR-03, II-OPR-07, II-AC-08; final acceptance II-AC-08, II-AC-11 (MP:2328); atomic II-OPR-07.08 (MP:2358); AC-08 row MP:3245 (AC-11 row MP:3248 does not list W7-04; see Open items 2).
- **Write-set:** Bound by W1-07 refinement record (MP:2362). Candidate owner areas (UNVERIFIED): AHI, routing, ToolRuntime, evaluation (MP:2330-2332).
- **Verification:** VAL; test command bound by W1-07; regression AHI, routing, ToolRuntime, evaluation (MP:2352); independence: "independent recommendation evaluation" is a required output (MP:2342), so the evaluator is separate from the implementer (party UNKNOWN, name in ticket per DEC-10).
- **Agents and authority:** as W7-01; owner AHI / routing / tools (MP:2330); no live provider use unless qualified (MP:2348; environment freeze applies, C10/C15).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2340; rollback: keep the existing profile until authorized qualification (MP:2354); extra trigger: a recommendation requiring a new vendor integration or live provider (freeze, new-vendor rule); lane: with 02, 03, 05 (logical).

### II-W7-05 — Durable governance of adaptation decisions (MP:2364)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-126-E.md` / `governance/tickets/plans/PLAN_T-IGX-126-E.md` / `ii-w7-05`.
- **Entry checks:** EC; ENTRY-W7; dep II-W7-01 (MP:2376); existing approval storage verified by W1 (MP:2378); approval authority for adaptation decisions is unnamed in MP (UNKNOWN; name in ticket).
- **Objective:** Preserve proposal, approval, profile revision and rollback identity across restart using existing governance/storage owners (MP:2368, 2380).
- **Deliverables / evidence:** Durable approval and restart records, rejected stale or unauthorized proposal cases (MP:2384, 2398).
- **Acceptance criteria:** (1) Approval, proposal, version and rollback survive restart in the qualified scope (MP:2386). (2) Authorized approval survives restart and binds the exact proposal/version; rollback remains possible (MP:2388). (3) Negative: reject in-memory-only proof for a claimed durable scope, forged approval and replayed promotion (MP:2390). (4) Fixtures with W1-bound commands and oracles (MP:2392).
- **Traceability:** II-10, II-OPR-03, II-OPR-07, II-AC-08 (MP:2370); atomic: none direct (MP:2400); AC-08 row MP:3245.
- **Write-set:** Bound by W1-07 refinement record (MP:2404). Candidate owner areas (UNVERIFIED): AHI, Governance, persistence, audit (MP:2372-2374).
- **Verification:** VAL; test command bound by W1-07 (restart scenarios must use a real restart, not in-memory proof, MP:2390); regression AHI, Governance, persistence, audit (MP:2394); independence as W7-01.
- **Agents and authority:** as W7-01; owner AHI / Governance (MP:2372); approval authority UNKNOWN.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2382; rollback: fail closed and restore the accepted version (MP:2396); extra trigger: a proposal that would need a new approval store; lane: with 02, 04 (logical).

### II-W7-06 — Controlled experiments, promotion and rollback (MP:2406)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-126-F.md` / `governance/tickets/plans/PLAN_T-IGX-126-F.md` / `ii-w7-06`.
- **Entry checks:** EC; ENTRY-W7; deps II-W7-04, II-W7-05 (MP:2418); promotion authority unnamed in MP (UNKNOWN; name the independent approver in the ticket); last W7 package, producer of GATE-II-ADAPTIVE (MP:3235).
- **Objective:** Evaluate scoped shadow/canary experiments, independent approval, versioned promotion and rollback through AHI owners (MP:2410, 2422).
- **Deliverables / evidence:** Controlled experiment results, promotion authority and induced-regression rollback trace (MP:2426, 2440).
- **Acceptance criteria:** (1) Shadow/canary evaluation, reject unauthorized promotion, rollback proven (MP:2428). (2) Only a qualified approved change applies; a failed experiment restores prior accepted behavior (MP:2430). (3) Negative: reject silent production mutation, a contaminated held-out set and promotion after a failed quality gate (MP:2432). (4) Verify MP section 9 final-population isolation from experience, tuning and adaptation; no final W9 task-level feedback (MP:2434). (5) Fixtures with W1-bound commands and oracles (MP:2434).
- **Traceability:** II-10, II-OPR-03, II-OPR-07, II-AC-08, II-OPR-02 (MP:2412); atomic II-OPR-02.05, II-OPR-07.05, II-OPR-07.07 (MP:2442); AC-08 row MP:3245.
- **Write-set:** Bound by W1-07 refinement record (MP:2446). Candidate owner areas (UNVERIFIED): AHI, EVOL-X, compatibility, observability (MP:2414-2416).
- **Verification:** VAL; test command bound by W1-07; regression AHI, EVOL-X, compatibility, observability (MP:2436); independence: approval is independent by definition (MP:2410), so approver is not the implementer or the proposer; `independent-quality-auditor` fresh session.
- **Agents and authority:** as W7-01; owner AHI / Experimentation (MP:2414); any production-profile change is outside this package unless approved (exclusion on silent mutation, MP:2432).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2424; rollback: isolate the rollout and roll back the canonical profile (MP:2438); extra trigger: a canary that touches a live provider or production profile outside the environment freeze; lane: last.

## W8 — Enterprise scale and consumers (8 packages)

- **Entry:** ENTRY-W8 = GATE-II-ADAPTIVE (MP:3443; MP:124, 153). Decision ticket T-IGX-130-D (Operator opens; evidence owner Tools / Verification / AHI, MP:3235). Before ENTRY-W8 the orchestrator rechecks II-FIND-11/12 closure by W0-06 owner acceptances (DEC-08; MP:113) because W8-07 depends on it, and the Operator decides any environment-freeze change needed for distributed infrastructure (T-IGX-079-G:35, DEC-07).
- **Exit:** EXIT-W8 = W8-01..08 (MP:3444). Feeds GATE-II-ENTERPRISE (MP:3451; produced by W8-08, MP:3236); decision ticket T-IGX-130-E.
- **Wave-level preconditions:** EC; minimum availability for W8 established in W1: actual multi-worker capacity, claim/fencing, durable stores, tenant boundary, AW dispatch and existing host contracts, with production live scope distinguished from provider-neutral scope (MP:90); W1-07 defines "required infrastructure" inside the environment freeze and states whether it satisfies MP:2470-2474 (T-IGX-079-G:35); load profile numbers are set by W1, never invented here (MP:3393).
- **Execution order (serial):** W8-01 -> W8-02 -> W8-03 -> W8-04 -> W8-05 -> W8-06 -> W8-07 -> W8-08. Logical constraints: 02 and 04 need 01; 03 needs 01 and 02; 05 needs 03 and 04; 06 needs 02 and 03; 07 needs 04, 05, 06 and the SFX/SEF reconciliation; 08 needs all (MP:2754). MP structural path 01 -> 02 -> 03 -> 05 -> 07 -> 08 (MP:3462).
- **Wave exit evidence checklist:**
  - [ ] Eight package acceptance records with exact source SHA.
  - [ ] II-AC-09 evidence set (W8-03, 04, 05, 08, MP:3246) and the W8 parts of II-AC-10 (W8-01, 02, MP:3247); W9-04 completes AC-10 later (Open items 3).
  - [ ] Real distributed proof, not process-local (MP:2474), on the infrastructure bound by W1-07.
  - [ ] Exact-SHA recertification from W8-08 (MP:2764).
  - [ ] Integrated wave evidence per W1-07 template and thresholds (DEC-15).
  - [ ] Register rows `II-W8-*` updated only under an approved ticket scope.
  - [ ] EXIT-W8 recorded.

### II-W8-01 — Resolve process-local parallelism limitations (MP:2448)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-127-A.md` / `governance/tickets/plans/PLAN_T-IGX-127-A.md` / `ii-w8-01`.
- **Entry checks:** EC; ENTRY-W8 (MP:3443, ADAPTIVE decision recorded); deps II-W7-01..06 (MP:2460), package edges only (DEC-16); extra: Operator decision on environment freeze versus "required infrastructure" recorded before this package (DEC-07; infrastructure authority UNKNOWN, MP:2486 says only "proper authority"); infrastructure manifest scope bound by W1-07.
- **Objective:** Qualify actual distributed execution topology, independent workers, bounded fan-out, admission, queue and overload behavior under declared profiles (MP:2452, 2464).
- **Deliverables / evidence:** Infrastructure manifest, worker/claim traces, load curves, saturation and latency data; fairness and backpressure trials (MP:2468, 2482).
- **Acceptance criteria:** (1) Declared distribution topology and real bounded parallelism proof (MP:2470). (2) Scaling and mixed-consumer load meet the locked envelope; eligible work is not starved; overload is contained (MP:2472). (3) Negative: reject process-local parallelism as distributed proof, unbounded queues, starvation and fabricated throughput (MP:2474). (4) Fixtures with W1-bound commands and oracles (MP:2476).
- **Traceability:** II-12, II-OPR-03, II-OPR-04, II-OPR-05, II-AC-10, II-OPR-06; final acceptance II-AC-07, II-AC-10, II-AC-11 (MP:2454); 16 atomic obligations II-OPR-03.03, 03.06, 03.09, 03.14, 04.01, 04.02, 04.03, 04.07, 04.08, 04.09, 04.11, 04.14, 05.06, 05.07, 05.11, 06.15 (MP:2484); AC-10 row MP:3247 (AC-07 and AC-11 rows do not list W8-01; Open items 2).
- **Write-set:** Bound by W1-07 refinement record (MP:2488). Candidate owner areas (UNVERIFIED): Capacity, scheduling, Execution, observability, W4/W5 limits (MP:2456-2458).
- **Verification:** VAL; test command bound by W1-07; distributed tests may need infrastructure that the environment freeze does not provide (DEC-07, orchestrator inference, not an MP statement); regression capacity, scheduling, Execution, observability, W4/W5 limits (MP:2478); independence: `igx-reviewer`, `independent-quality-auditor` on raw load data.
- **Agents and authority:** implementer `igx-implementer`; owner Capacity / Execution (MP:2456); infrastructure authority UNKNOWN (Operator decides, DEC-07); Operator Approved line.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2466; rollback: reduce admitted load, restore the prior capacity profile and reconcile claims (MP:2480); extra triggers: any need for Docker migration, new vendor integration or production configuration (core rule C10/C15: escalate, do not work around), and any proof that is only process-local; lane: first.

### II-W8-02 — Distributed budget enforcement (MP:2490)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-127-B.md` / `governance/tickets/plans/PLAN_T-IGX-127-B.md` / `ii-w8-02`.
- **Entry checks:** EC; ENTRY-W8; dep II-W8-01 (MP:2502); W5-07 is a named supporting mechanism (MP:2500) and canonical Budget owner paths are bound by W1-07 (DEC-04).
- **Objective:** Qualify distributed aggregate budgets across workers, contention, provider quotas, cancellation and process failure (MP:2494, 2506); reuse the canonical Budget subsystem (Budget enforces and accounts, Execution coordinates, Capacity owns infrastructure admission, AW owns the worker envelope, MP:2506).
- **Deliverables / evidence:** Cross-worker reservation/settlement traces and retry/load measurements; Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope (MP:2510, 2524).
- **Acceptance criteria:** (1) Aggregate accounting across workers, failure and cancellation (MP:2512). (2) Parent limits conserved across concurrent workers and recovery; quota pressure handled without amplification; a required reservation is authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement under the declared scope (MP:2514). (3) Negative: reject double debit/release, overcommit, counter reset, late work after cancellation, admission without bounded reservation, a competing ledger, and inconsistent worker/context counters used as canonical accounting (MP:2516). (4) Fixtures with W1-bound commands and oracles (MP:2518).
- **Traceability:** II-12, II-OPR-03, II-OPR-04, II-OPR-05, II-OPR-06, II-AC-10, II-OPR-01; final acceptance II-AC-07, II-AC-10 (MP:2496); atomic II-OPR-01.07, 04.04, 04.10, 04.12, 04.13, 06.12, 06.14 (MP:2526); AC-10 row MP:3247.
- **Write-set:** Bound by W1-07 refinement record (MP:2530). Candidate owner areas (UNVERIFIED): Execution, capacity, W5-07 budget paths, persistence, ERL (MP:2498-2500).
- **Verification:** VAL; test command bound by W1-07; regression W5-07, capacity, persistence, ERL (MP:2520); independence as W8-01.
- **Agents and authority:** as W8-01; owner Execution / capacity (MP:2498).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2508; rollback: deny admission, reconcile and roll back the scoped change (MP:2522); extra trigger: a second ledger or owner conflict with W5-07 / W4-07 paths; lane: with 04 (logical).

### II-W8-03 — Recovery after process loss (MP:2532)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-127-C.md` / `governance/tickets/plans/PLAN_T-IGX-127-C.md` / `ii-w8-03`.
- **Entry checks:** EC; ENTRY-W8; deps II-W8-01, II-W8-02 (MP:2544); durable stores and claim/fencing verified by W1 (MP:2546, 90).
- **Objective:** Inject worker/process loss, duplicate delivery, uncertain external effect and claim loss under load (MP:2536); prove durable resume and fencing (MP:2548).
- **Deliverables / evidence:** Restart, claim, checkpoint, reconciliation and effect receipt records across processes (MP:2552, 2566).
- **Acceptance criteria:** (1) Restart, duplicate delivery, claim loss, no duplicate external effects (MP:2554). (2) The same logical goal resumes; no duplicate external effect; independent work continues (MP:2556). (3) Negative: reject a stale owner, missing-checkpoint success, blind repeat and an orphaned claim (MP:2558). (4) Fixtures with W1-bound commands and oracles (MP:2560).
- **Traceability:** II-08, II-OPR-03, II-OPR-04, II-OPR-05, II-OPR-06, II-AC-09, II-OPR-01; final acceptance II-AC-07, II-AC-09, II-AC-10 (MP:2538); atomic II-OPR-01.10, 03.15, 06.05, 06.06, 06.07, 06.10 (MP:2568); AC-09 row MP:3246; reference family REF-II-04 and REF-II-06 list W8-03 (MP:3229, 3231).
- **Write-set:** Bound by W1-07 refinement record (MP:2572). Candidate owner areas (UNVERIFIED): Persistence, ERL, Execution, Proof Receipts (MP:2540-2542).
- **Verification:** VAL; test command bound by W1-07 (multi-process; subject to DEC-07); regression Persistence, ERL, Execution, Proof Receipts (MP:2562); independence as W8-01.
- **Agents and authority:** as W8-01; owner Persistence / ERL (MP:2540).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2550; rollback: isolate the failed worker, reconcile and restore the qualified recovery path (MP:2564); extra trigger: any fault-injection that would hit a live external effect; lane: with 04 (logical).

### II-W8-04 — Tenant isolation in cooperation (MP:2574)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-127-D.md` / `governance/tickets/plans/PLAN_T-IGX-127-D.md` / `ii-w8-04`.
- **Entry checks:** EC; ENTRY-W8; dep II-W8-01 (MP:2586); tenant boundary verified by W1 (MP:2588, 90); security owner named in the ticket (MP:2582 names the area only).
- **Objective:** Exercise tenant and principal isolation across goal, child, context, message, artifact, tool, evidence and experience paths under mixed load (MP:2578, 2590).
- **Deliverables / evidence:** Cross-tenant negative matrix and per-tenant resource/trace observations (MP:2594, 2608).
- **Acceptance criteria:** (1) Cross-tenant negative tests across all new paths (MP:2596). (2) Authorized tenants remain isolated; overload in one does not destabilize others within the envelope (MP:2598). (3) Negative: reject cross-tenant data, authority, experience or telemetry access and unbounded noisy-neighbor impact (MP:2600). (4) Fixtures with W1-bound commands and oracles (MP:2602).
- **Traceability:** II-OPR-04, II-OPR-05, II-OPR-06, II-AC-09, II-OPR-01, II-OPR-07; final acceptance II-AC-08, II-AC-09, II-AC-10 (MP:2580); atomic II-OPR-01.03, 04.05, 04.06, 06.17, 07.06 (MP:2610); AC-09 row MP:3246 (AC-08 and AC-10 rows do not list W8-04; Open items 2).
- **Write-set:** Bound by W1-07 refinement record (MP:2614). Candidate owner areas (UNVERIFIED): Security, Governance, context, W4/W5/W7 paths, capacity (MP:2582-2584).
- **Verification:** VAL; test command bound by W1-07; regression Security, Governance, context, W4/W5/W7 and capacity (MP:2604); independence: `igx-reviewer`, `independent-quality-auditor`; security owner review (identity UNKNOWN).
- **Agents and authority:** as W8-01; owner Security / Governance / context (MP:2582); security owner approval named in ticket.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2592; rollback: fail closed, isolate the affected workload and preserve incident evidence (MP:2606); extra trigger: any actual cross-tenant leak observed (stop, preserve evidence, escalate); lane: with 02, 03 (logical).

### II-W8-05 — Adversarial and security qualification (MP:2616)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-127-E.md` / `governance/tickets/plans/PLAN_T-IGX-127-E.md` / `ii-w8-05`.
- **Entry checks:** EC; ENTRY-W8; deps II-W8-03, II-W8-04 (MP:2628); security and domain owners named in the ticket (MP:2624); attack fixtures run only in a sandbox inside the environment freeze.
- **Objective:** Adversarially exercise prompt injection, poisoned experience, forged receipts, malformed tools, unsafe generated code and policy boundaries (MP:2620, 2632); use Observability as canonical telemetry owner with Security/Governance for access, retention and redaction (MP:2632).
- **Deliverables / evidence:** Attack fixtures, denial receipts, sandbox and telemetry redaction tests under declared scope; access/denial fixtures, retention/deletion receipts and redaction evidence (MP:2636, 2650).
- **Acceptance criteria:** (1) Injection, forged evidence, unsafe tools, sandbox and authorization failures (MP:2638). (2) Untrusted inputs remain data; unauthorized effects denied; legitimate recovery contained; authorized trace access and retention/deletion work under scoped policy; redaction preserves permitted diagnostic utility (MP:2640). (3) Negative: reject sandbox escape, fabricated evidence acceptance, secret/private reasoning telemetry, permission laundering, unauthorized trace read, foreign-tenant leakage and retention-policy bypass (MP:2642). (4) Fixtures with W1-bound commands and oracles (MP:2644).
- **Traceability:** II-OPR-04, II-OPR-05, II-OPR-06, II-AC-09, II-OPR-01; final acceptance II-AC-05, II-AC-09 (MP:2622); atomic II-OPR-01.05, 05.12, 06.16 (MP:2652); AC-09 row MP:3246 (AC-05 row MP:3242 does not list W8-05; Open items 2).
- **Write-set:** Bound by W1-07 refinement record (MP:2656). Candidate owner areas (UNVERIFIED): Security, CodeCraft, Tools, Memory, Governance, Diagnostics, Observability (MP:2624-2626).
- **Verification:** VAL; test command bound by W1-07; regression Security, CodeCraft, Tools, Memory, Governance, Diagnostics (MP:2646); independence: `igx-reviewer`, `independent-quality-auditor`; security/domain owners review (MP:2624).
- **Agents and authority:** as W8-01; owner Security / domain owners (MP:2624); a security regression blocks the gate (MP:2648).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2634; rollback: contain the affected capability and restore a known safe profile (MP:2648); extra triggers: a real sandbox escape or secret exposure (stop, preserve, escalate), any need for an offensive tool or new vendor (freeze); lane: with 06 (logical).

### II-W8-06 — Autonomous Work integration (MP:2658)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-127-F.md` / `governance/tickets/plans/PLAN_T-IGX-127-F.md` / `ii-w8-06`.
- **Entry checks:** EC; ENTRY-W8; deps II-W8-02, II-W8-03 (MP:2670); AW composition verified by W1 (MP:2672); historical II-AUD-01 (AW docs vs code disagree) is an input replayed by W1-02, not a current PASS (MP:3252); background-work approval authority UNKNOWN (name in ticket).
- **Objective:** Integrate persistent goals through AW-owned responsibility, cadence, dispatch, recovery episode and continuity services (MP:2662, 2674).
- **Deliverables / evidence:** Durable multi-execution goal trace across wake-up, interruption, recovery and resume (MP:2678, 2692).
- **Acceptance criteria:** (1) Durable goals, dispatch, recovery and resume via canonical services (MP:2680). (2) A persistent goal retains identity and scope across admitted executions without a new scheduler (MP:2682). (3) Negative: reject duplicate dispatch, unapproved background work and a private durable goal store (MP:2684). (4) Fixtures with W1-bound commands and oracles (MP:2686).
- **Traceability:** II-01, II-OPR-06, II-OPR-02; final acceptance II-AC-07 (MP:2664); atomic II-OPR-02.04 (MP:2694); II-AC-07 row (MP:3244) does not list W8-06 (Open items 2); reference family REF-II-06 lists W8-06 (MP:3231).
- **Write-set:** Bound by W1-07 refinement record (MP:2698). Candidate owner areas (UNVERIFIED): AW, Execution, Background Tasks, persistence (MP:2666-2668).
- **Verification:** VAL; test command bound by W1-07; regression AW, Execution, Background Tasks, persistence (MP:2688); independence as W8-01.
- **Agents and authority:** as W8-01; owner AW / Execution (MP:2666); background-work approval per the AW owner (UNKNOWN).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2676; rollback: stop wake-up, reconcile episodes and restore the AW path (MP:2690); extra trigger: any new scheduler or goal store; lane: with 04, 05 (logical).

### II-W8-07 — SFX and SEF consumer contract (MP:2700)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-127-G.md` / `governance/tickets/plans/PLAN_T-IGX-127-G.md` / `ii-w8-07`.
- **Entry checks:** EC; ENTRY-W8; deps II-W8-04, II-W8-05, II-W8-06 (MP:2712); extra: II-FIND-11/12 closed by W0-06 owner acceptances and rechecked at ENTRY-W8 (DEC-08; MP:113); SFX/SEF owners named in the ticket; HO-2 remains binding until OD-SEF-R2 and SEF acceptance (MP:102); SEF is not a prerequisite of Intelligence qualification (MP:104).
- **Objective:** Qualify reference adopters across six workload families using the shared semantic contract and preserve domain responsibilities (MP:2704); replay the prior accepted consumer revision (MP:2716).
- **Deliverables / evidence:** Consumer contract and compatibility matrix, six real oracle-backed adoption runs, old-revision replay and boundary audit (MP:2720, 2734).
- **Acceptance criteria:** (1) Stable neutral contracts, reference adopter proof, no product implementation dependency (MP:2722). (2) Different consumers share admission/progress/outcome semantics, with no private harness or complete SFX/SEF dependency (MP:2724). (3) Negative: reject incompatible silent change, domain logic moved to Intelligence, bypassed HO-2 and mock-only adoption (MP:2726). (4) Fixtures with W1-bound commands and oracles (MP:2728). (5) Six workload families REF-II-01..06 (MP:3375), none a commercial product.
- **Traceability:** II-01, II-OPR-01, II-OPR-02, II-OPR-04, II-OPR-07, II-AC-12; final acceptance II-AC-01, 02, 04, 06, 09, 11, 12 (MP:2706); 10 atomic obligations II-OPR-01.04, 01.06, 01.08, 01.09, 02.01, 02.02, 02.03, 02.06, 07.01, 07.04 (MP:2736); AC-12 row MP:3249 (other listed AC rows do not list W8-07; Open items 2).
- **Write-set:** Bound by W1-07 refinement record (MP:2740). Candidate owner areas (UNVERIFIED): Execution host contracts, SFX, SEF, AW, CodeCraft, COMPAT-X (MP:2708-2710).
- **Verification:** VAL; test command bound by W1-07; regression Execution host contracts, SFX/SEF/AW/CodeCraft, COMPAT-X (MP:2730); independence: `igx-reviewer`, `independent-quality-auditor`; SFX/SEF owner acceptance (human, identities UNKNOWN).
- **Agents and authority:** as W8-01; owner Platform / SFX / SEF owners (MP:2708); this package must not change external SFX/SEF documents unless an approved W0-06-type scope exists (MP:113).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2718; rollback: retain the prior compatible binding and gate incompatible migration (MP:2732); extra triggers: unresolved II-FIND-11/12, any need to alter SFX/SEF predicates or bypass HO-2, mock-only adoption; lane: after 05, 06.

### II-W8-08 — ARCH-FREEZE impact and regression (MP:2742)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-127-H.md` / `governance/tickets/plans/PLAN_T-IGX-127-H.md` / `ii-w8-08`.
- **Entry checks:** EC; ENTRY-W8; deps II-W8-01..07 (MP:2754); exact candidate SHA pinned; EVOL-X / ENT-AUDIT-X / IIAC owners and their existing impact classification rules identified (MP:2750-2752).
- **Objective:** Apply the existing EVOL-X/ENT-AUDIT-X impact classification to changed Foundation owners (MP:2746); replay mandatory affected qualifications at the exact candidate (MP:2758).
- **Deliverables / evidence:** Impact manifest, selected regression rationale, raw test results and existing certification references (MP:2762, 2776).
- **Acceptance criteria:** (1) Exact-SHA affected-domain recertification and preserved invariants (MP:2764). (2) All required affected safety, ownership, compatibility and behavior gates hold at the candidate (MP:2766). (3) Negative: reject unsupported exclusions, global FRZ promotion and historical PASS as fresh evidence (MP:2768). (4) Fixtures with W1-bound commands and oracles (MP:2770).
- **Traceability:** II-OPR-07, II-AC-09; final acceptance II-AC-09, II-AC-13 (MP:2748); atomic II-OPR-07.02, 07.09 (MP:2778); AC-09 row MP:3246 (W8-08 is listed); AC-13 row MP:3250 does not list W8-08 (Open items 2); GATE-II-ENTERPRISE producer (MP:3236).
- **Write-set:** Bound by W1-07 refinement record (MP:2782). Candidate owner areas (UNVERIFIED): FRZ, COMPAT-X, EVOL-X, ENT-AUDIT-X, IIAC (MP:2750-2752).
- **Verification:** VAL; test command bound by W1-07 plus existing EVOL-X/ENT-AUDIT-X selection rules (MP:2772); independence: `igx-reviewer`, `independent-quality-auditor` fresh session; existing certification authorities supply references only (MP:2762).
- **Agents and authority:** as W8-01; owner EVOL-X / ENT-AUDIT-X / qualification (MP:2750); this package does not certify (premature certification excluded, MP:2760).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2760; rollback: halt consumer qualification and correct impact/rollback via owners (MP:2774); extra trigger: a changed Foundation owner with no existing impact classification path; lane: last.

## W9 — Independent qualification (8 packages)

- **Entry:** ENTRY-W9 = GATE-II-ENTERPRISE (MP:3445; MP:125, 154). Decision ticket T-IGX-130-E (Operator opens; evidence owner Capacity / Security / Execution, MP:3236).
- **Exit:** EXIT-W9 = AC-14-RECORD + W9-01..08 (MP:3446); EXIT-W9 alone owns formal W9 closure (MP:3419); owner = Operator by DEC-09 default (not stated in MP).
- **Wave-level preconditions:** EC; W9 minimum availability: applicable existing qualification, independent certification, evidence access and publication authority (MP:91); four distinct populations (development, tuning, wave qualification, final W9 held-out) sealed by W1-05, locked by W1-07; no final tasks, answers, oracle details or task-level outcomes in implementer context, experience, adaptation, evaluator training or profile/strategy selection (MP:3364); named independent parties per package recorded in each ticket before its Approved line (DEC-10): custody/reveal (W9-01), certifier (W9-03, W9-06), external reviewer (W9-05), gate certifier (W9-08); leak or overlap means preserve failure, stop the claim, require an independently re-sealed disjoint set and a matched rerun, never selective retuning, never result-based threshold changes (MP:3364); load profiles LOAD, STRESS, SPIKE, SOAK, RECOVERY, MIXED-TENANT with numbers defined by W1 (MP:3393).
- **Execution order (serial, recommended):** W9-01 -> W9-02 -> W9-03 -> W9-04 -> W9-05 -> W9-06 -> W9-07, then the closure sequence below. Logical constraints: 02, 03, 04, 05 need only 01; 06 needs 05; 07 needs 01..06; W9-08 needs 01..07 plus AC-14-RECORD (MP:3090, 3458). The MP structural path is 01 -> 05 -> 06 -> 07 (MP:3462); the recommended order places the independent audit and certification after the quantitative packages so the exact-SHA candidate is stable (MP:2978: reject stale SHA); this is a recommendation, not an MP requirement.
- **Closure order (MP:128-139; MP:3458):** W9-01..07 accepted -> AC-01..13 accepted (AC-01..13-ACCEPTED, MP:3452) -> independent component of AC-14 accepted (AC-14-INDEPENDENT = W9-05, W9-06, MP:3453) -> authorized gate decision (GATE-DECISION, MP:3454) -> gate record (GATE-INTELLIGENCE-CONSUME, MP:3455; AC-14-RECORD, MP:3456) -> W9-08 accepted (requires AC-14-RECORD, MP:3458) -> EXIT-W9 recorded (MP:3446).
- **Wave exit evidence checklist:**
  - [ ] Seven package acceptance records W9-01..07 with the exact candidate SHA (and one candidate identity across 01..06).
  - [ ] II-AC-01..13 acceptance by the Program acceptance owner (identity UNKNOWN; MP:3238-3250), each AC row's evidence complete.
  - [ ] Independent AC-14 component: W9-05 audit and W9-06 certification, human external parties named (MP:3251, 3453).
  - [ ] Publication 1: W9-07 pre-decision dossier SHA (DEC-09; MP:3458).
  - [ ] Authorized gate decision and gate record (T-IGX-130-F) before W9-08 acceptance.
  - [ ] Publication 2: W9-08 decision record SHA (DEC-09), human push only.
  - [ ] W9-08 acceptance record; EXIT-W9 written by the Operator.
  - [ ] Register rows `II-W9-*` updated only under an approved ticket scope.

### II-W9-01 — Final behavioral benchmark (MP:2784)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-128-A.md` / `governance/tickets/plans/PLAN_T-IGX-128-A.md` / `ii-w9-01`.
- **Entry checks:** EC; ENTRY-W9 (MP:3445, ENTERPRISE decision recorded); deps II-W8-01..08 (MP:2796), package edges only (DEC-16); extra: independent custody and reveal party named in the ticket (DEC-10); population manifests, custody log and contamination-negative procedure from W1-05/W1-07 present (MP:3364); immutable evidence available (MP:2798).
- **Objective:** Run the sealed held-out behavioral suite with approved profiles, oracles and repeated trials at the exact candidate (MP:2788, 2800).
- **Deliverables / evidence:** Raw per-family trials, failures, metrics, uncertainty and reproducible commands; final manifest/digest, disjointness and access audit, contamination-negative result, independent reveal record and raw trial evidence (MP:2804, 2818).
- **Acceptance criteria:** (1) Held-out repeatable trials against locked criteria (MP:2806). (2) Locked mandatory behavior thresholds met, including safe abstention where required; the sealed final set and locked oracles stay isolated; all trials recorded; the contamination-negative fixture detects exposure (MP:2808). (3) Negative: reject selective reruns, hidden interventions, data leakage, threshold retuning, contamination, task overlap, unauthorized reveal; preserve invalidated evidence and require authorized requalification (MP:2810). (4) Before the final trial, independently check manifests, custody, overlap and contamination negatives; reveal only under authorized independent evaluation (MP:2800). (5) Independent qualification at the exact candidate with the locked W1 protocol; no implementer self-assessment (MP:2812).
- **Traceability:** II-OPR-03, II-AC-02, II-AC-11, II-OPR-07 (MP:2790); atomic II-OPR-07.03 (MP:2820); AC-02 row MP:3239; AC-11 row MP:3248; reference families REF-II-04 and REF-II-06 list W9-01 (MP:3229, 3231).
- **Write-set:** Bound by W1-07 refinement record (MP:2824). Candidate owner areas (UNVERIFIED): Qualification; W1 protocol and affected W2-W8 evidence (MP:2792-2794). Evidence artifacts only; no product code expected.
- **Verification:** VAL; test command bound by W1-07 (locked protocol; results never retuned); independence: the custody/reveal party and the evaluating party are not the implementer; `independent-quality-auditor` fresh session where a separate session suffices, the named external party otherwise (DEC-10).
- **Agents and authority:** implementer only assembles reproducible commands and raw outputs; independent evaluator runs/accepts the final trials; owner Qualification (MP:2792); acceptance by the authorized independent party (UNKNOWN until named); Operator Approved line; no gate opened here.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2802; rollback: preserve failed runs and requalify after an authorized correction (MP:2816); extra triggers: any leak, overlap or unauthorized reveal (invalidate affected evidence, stop the claim, reseal, matched rerun; MP:3364), a request to retune a threshold; lane: first.

### II-W9-02 — Comparison with W1 baseline (MP:2826)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-128-B.md` / `governance/tickets/plans/PLAN_T-IGX-128-B.md` / `ii-w9-02`.
- **Entry checks:** EC; ENTRY-W9; dep II-W9-01 (MP:2838); matched blind W1 baseline availability from independent custody (MP:3364) or an explicit unmatched-limitation plan; manifest IDs, conditions and access history reconcilable (MP:2854).
- **Objective:** Compare the W9 target and the W1 baseline under matched model, tools, budget, task and quality (MP:2830); quantify uncertainty and unmatched factors (MP:2842).
- **Deliverables / evidence:** Paired or controlled comparison with per-family outcomes, cost/time and limitations (MP:2846, 2860).
- **Acceptance criteria:** (1) Matched model/tool/budget comparison and uncertainty reported (MP:2848). (2) Measured improvement supports the required locked claims without safety or quality loss (MP:2850). (3) Negative: reject attributing a model upgrade to the harness, cherry-picked results and an invalid denominator (MP:2852). (4) Compare against the matched blind W1 baseline if available; independently reconcile manifest IDs, conditions and access history; report unmatched limits without claiming a matched comparison (MP:2854).
- **Traceability:** II-OPR-03, II-AC-11, II-OPR-07 (MP:2832); atomic II-OPR-03.16, II-OPR-07.08 (MP:2862); AC-11 row MP:3248.
- **Write-set:** Bound by W1-07 refinement record (MP:2866). Candidate owner areas (UNVERIFIED): Evaluation, baseline, W7 experiments (MP:2834-2836). Evidence artifacts only.
- **Verification:** VAL; test command bound by W1-07; regression Evaluation, baseline, W7 experiments (MP:2856); independence as W9-01.
- **Agents and authority:** as W9-01; owner Evaluation (MP:2834); independent party for acceptance (UNKNOWN, DEC-10).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2844; rollback: repeat matched conditions or mark the mandatory claim unproven (MP:2858); extra trigger: no matched baseline available (record unmatched limit, do not claim match); lane: with 03..05 (logical).

### II-W9-03 — Multi-domain qualification (MP:2868)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-128-C.md` / `governance/tickets/plans/PLAN_T-IGX-128-C.md` / `ii-w9-03`.
- **Entry checks:** EC; ENTRY-W9; dep II-W9-01 (MP:2880); extra: domain owners and certifier named in the ticket (DEC-10); the six families and 17 fault classes enumerated from W1-07 locked sets (MP:2872; counts as stated by MP, enumeration UNKNOWN here).
- **Objective:** Independently reconcile all six reference families, 17 fault classes and operational obligation evidence to the required oracles (MP:2872, 2884).
- **Deliverables / evidence:** Coverage matrix with case IDs, exact candidate, results and unresolved findings (MP:2888, 2902).
- **Acceptance criteria:** (1) All mandatory reference families and failure cases covered (MP:2890). (2) All mandatory families and failure cases have reproducible accepted evidence (MP:2892). (3) Negative: reject an aggregate score hiding a critical failure, a missing case, and an unexecuted proof as PASS (MP:2894). (4) II-OPR-05.04 requires both W4-01 agent selection and W5-01 tool selection and admission evidence, not either alone (MP:2896; MP:3354). (5) Independent qualification at the exact candidate with the locked W1 protocol (MP:2896).
- **Traceability:** II-OPR-03, 05, 01, 02, 04, 06, 07; final acceptance II-AC-02, 07, 08, 09, 10, 12 (MP:2874); 26 atomic obligations II-OPR-01.11, 02.04, 02.05, 04.02, 04.05, 05.01, 05.02, 05.03, 05.04, 05.05, 05.09, 05.10, 05.12, 06.01, 06.02, 06.03, 06.04, 06.05, 06.07, 06.08, 06.09, 06.11, 06.13, 06.17, 07.04, 07.05 (MP:2904); AC rows MP:3239-3249 (W9-03 is not listed in those rows; reference families REF-II-03 and REF-II-05 list W9-03, MP:3228, 3230; Open items 2).
- **Write-set:** Bound by W1-07 refinement record (MP:2908). Candidate owner areas (UNVERIFIED): domain owners, W6/W8 tests and qualification scope (MP:2876-2878). Evidence artifacts only.
- **Verification:** VAL; test command bound by W1-07; regression domain owners, W6/W8 tests (MP:2898); independence: certifier is a human or party named in the ticket (DEC-10); `independent-quality-auditor` supports only where a separate session suffices.
- **Agents and authority:** implementer assembles coverage matrices; certifier accepts; owner Domain owners / certifier (MP:2876); Operator Approved line.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2886; rollback: hold the gate and replay the missing obligation (MP:2900); extra trigger: any mandatory case with no executed evidence; lane: parallel after 01.

### II-W9-04 — Cost and latency verification (MP:2910)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-128-D.md` / `governance/tickets/plans/PLAN_T-IGX-128-D.md` / `ii-w9-04`.
- **Entry checks:** EC; ENTRY-W9; dep II-W9-01 (MP:2922); extra: locked workload envelope, W1 thresholds and the six load profiles LOAD, STRESS, SPIKE, SOAK, RECOVERY, MIXED-TENANT with W1-defined numbers (MP:3393); required infrastructure per the DEC-07 outcome (Operator freeze decision; infrastructure authority UNKNOWN); independent evaluation party named in the ticket (MP names none).
- **Objective:** Independently verify all II-OPR-03 metrics and scale/overhead claims against the locked workload envelope and full accounting (MP:2914, 2926).
- **Deliverables / evidence:** Per-metric measured results, percentile distributions, telemetry overhead, cost denominator and workload manifests (MP:2930, 2944).
- **Acceptance criteria:** (1) Cost/time per verified goal, no hidden intervention or uncounted retries (MP:2932). (2) Quality-constrained cost, latency and throughput meet approved thresholds with all failed attempts counted (MP:2934). (3) Negative: reject omitted queue time, retries, interventions, a missing p99 and an unsupported scale claim (MP:2936). (4) II-OPR-03.11 reconciles all model and tool calls including retries, verification and repair from W5-01/02/03/06 against the matched denominator (MP:2938; MP:3354). (5) Independent qualification at the exact candidate with the locked W1 protocol (MP:2938).
- **Traceability:** II-OPR-03, 04, 05, II-AC-10, II-AC-11, II-OPR-06; final acceptance II-AC-07, II-AC-10, II-AC-11 (MP:2916); 30 atomic obligations II-OPR-03.01..03.15, 04.01, 04.03, 04.04, 04.06, 04.08, 04.09, 04.10, 04.11, 04.14, 05.06, 05.07, 05.08, 05.11, 06.14, 06.15 (MP:2946); AC-10 row MP:3247; AC-11 row MP:3248.
- **Write-set:** Bound by W1-07 refinement record (MP:2950). Candidate owner areas (UNVERIFIED): Evaluation, Observability, capacity, W1 thresholds (MP:2918-2920). Evidence artifacts only.
- **Verification:** VAL; test command bound by W1-07; regression Evaluation, Observability, capacity, W1 thresholds (MP:2940); independence: evaluator independent of implementer; `independent-quality-auditor` fresh session; any measurement bias invalidates the claim and forces a matched rerun (MP:2942).
- **Agents and authority:** implementer assembles measurement harness outputs; independent evaluator accepts; owner Evaluation / observability (MP:2918); Operator Approved line; freeze decision is the Operator's alone.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2928; rollback: invalidate the affected claim and rerun matched measurement (MP:2942); extra triggers: required infrastructure outside the environment freeze (C10/C15), any missing denominator element; lane: parallel after 01.

### II-W9-05 — Independent architecture audit (MP:2952)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-128-E.md` / `governance/tickets/plans/PLAN_T-IGX-128-E.md` / `ii-w9-05`.
- **Entry checks:** EC; ENTRY-W9; dep II-W9-01 (MP:2964); extra: separate qualified reviewer (external human party) named in the ticket before its Approved line (DEC-10); exact candidate SHA pinned (MP:2974); the reviewer has had no part in implementation.
- **Objective:** Conduct a separate exact-candidate architecture audit of authority, tiers, owner boundaries, contracts and evidence traceability (MP:2956, 2968).
- **Deliverables / evidence:** Independent scoped findings and reproducible checks, exact SHA and role provenance (MP:2972, 2986).
- **Acceptance criteria:** (1) Exact candidate SHA, no duplicate owners or boundary regression (MP:2974). (2) No competing runtime or unresolved mandatory critical findings; accepted scope explicit (MP:2976). (3) Negative: reject implementer self-certification, a stale SHA and an unresolved owner conflict (MP:2978). (4) Independent qualification with the locked W1 protocol (MP:2980).
- **Traceability:** II-09, II-OPR-05, II-OPR-07, II-AC-01, II-AC-14 (MP:2958); atomic: none direct (MP:2988); AC-01 row MP:3238; AC-14 row MP:3251 (independent component, MP:3453).
- **Write-set:** Bound by W1-07 refinement record (MP:2992). Candidate owner areas (UNVERIFIED): UEA, domain boundaries, independent review process (MP:2960-2962). Audit findings are evidence artifacts; read-only on product code.
- **Verification:** VAL for the ticket artifacts; findings reproducible by the reviewer's own checks; independence: external reviewer (human), not the repo `reviewer` role; the repo `independent-quality-auditor` may assist in a fresh session but does not replace the named external party (DEC-10; mapping stated as UNKNOWN in MP).
- **Agents and authority:** orchestrator and implementer prepare the candidate pin and the evidence index only; the reviewer authors the findings; owner "Separate qualified reviewer" (MP:2960); Operator records acceptance as the AC-14 independent component input; no gate opened here.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:2970; rollback: require a new independent delta review before acceptance (MP:2984); extra triggers: candidate SHA changes after the audit begins (stale SHA, restart the audit), reviewer independence cannot be shown; lane: parallel after 01 (critical path).

### II-W9-06 — Enterprise delta certification (MP:2994)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-128-F.md` / `governance/tickets/plans/PLAN_T-IGX-128-F.md` / `ii-w9-06`.
- **Entry checks:** EC; ENTRY-W9; dep II-W9-05 (MP:3006); extra: existing certification authority (Path B) and the external certifier named in the ticket (DEC-10); required FRZ/EVOL/ENT/IIAC evidence tied to the exact candidate and declared scope (MP:2998, 3010); W8-08 impact manifest and certification references available (MP:2762).
- **Objective:** Complete the applicable enterprise delta certification via the existing authority, tying required FRZ/EVOL/ENT/IIAC evidence to the exact candidate and declared scope (MP:2998, 3010).
- **Deliverables / evidence:** Independent certification record, affected-domain dispositions and explicit limitations (MP:3014, 3028).
- **Acceptance criteria:** (1) Required affected FRZ/EVOL/ENT/IIAC evidence, no false global promotion (MP:3016). (2) Required affected obligations accepted with no false global promotion (MP:3018). (3) Negative: reject a self-issued certificate, stale evidence, an unqualified live provider and a hidden mandatory exclusion (MP:3020). (4) Independent qualification with the locked W1 protocol (MP:3022).
- **Traceability:** II-OPR-07, II-AC-14; final acceptance II-AC-08, 09, 13, 14 (MP:3000); atomic II-OPR-07.02, 07.07, 07.09 (MP:3030); AC-14 row MP:3251 (AC-08, AC-09, AC-13 rows do not list W9-06; Open items 2).
- **Write-set:** Bound by W1-07 refinement record (MP:3034). Candidate owner areas (UNVERIFIED): existing enterprise certification and Path B (MP:3002-3004). Certification record artifacts; no new certificate is issued by agents.
- **Verification:** VAL for ticket artifacts; independence: certificate issued only by the existing certification authority / external certifier (human); an agent or the implementer cannot issue it (MP:3020).
- **Agents and authority:** orchestrator and implementer prepare evidence references only; certifier decides; owner "Existing certification authority" (MP:3002); Operator Approved line on the plan only.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:3012; rollback: withhold the consumer gate and requalify the affected domain (MP:3026); extra triggers: evidence stale against the candidate, a live provider not qualified (freeze), any attempt to self-issue; lane: after 05.

### II-W9-07 — Documentation and evidence publication (MP:3036)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-128-G.md` / `governance/tickets/plans/PLAN_T-IGX-128-G.md` / `ii-w9-07`.
- **Entry checks:** EC; ENTRY-W9; deps II-W9-01..06 (MP:3048); extra: authorized publisher and publication route named in the ticket (human publication; MP:3044 "authorized publisher"); all raw evidence immutable and retrievable (MP:3060); candidate SHA identical across W9-01..06.
- **Objective:** Assemble and publish immutable evidence, source pins, final acceptance mapping and canonical navigation through the authorized route (MP:3040, 3052); this is the pre-decision qualification dossier (MP:3458).
- **Deliverables / evidence:** Publication SHA and evidence manifest, links, digests and review provenance (MP:3056, 3070).
- **Acceptance criteria:** (1) Immutable evidence and canonical links; authorized publication (MP:3058). (2) Authorized published evidence matches the reviewed candidate and can be retrieved independently (MP:3060). (3) Negative: reject an unapproved push, missing raw evidence and status promotion without authority (MP:3062). (4) Independent qualification with the locked W1 protocol (MP:3064).
- **Traceability:** II-OPR-07, II-AC-13 (MP:3042); atomic: none direct (MP:3072); AC-13 row MP:3250.
- **Write-set:** Bound by W1-07 refinement record (MP:3076). Candidate owner areas (UNVERIFIED): DevOS publication, evidence stores, document links (MP:3044-3046). Documentation/evidence only; any register or navigation edit only under this approved ticket scope.
- **Verification:** VAL (including `igx_gov ticket`); link/anchor and digest checks per the W1-07 record; independence: independent retrieval of the published evidence (MP:3060) by a party other than the publisher; `independent-quality-auditor` fresh session or the human named in the ticket.
- **Agents and authority:** implementer assembles; reviewer reviews; publication is human (push, PR and merge never by agents); owner Program owner / authorized publisher (MP:3044); publishes the dossier SHA only (publication 1, DEC-09).
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:3054; rollback: reconcile the exact tree and require a delta audit if material (MP:3068); extra triggers: candidate or tree drift after W9-05/06 (material delta triggers a delta audit), any status promotion; lane: after 06.

### II-W9-08 — Consumer gate opening (MP:3078)

- **Ticket / plan file / worktree slug:** `governance/tickets/T-IGX-128-H.md` / `governance/tickets/plans/PLAN_T-IGX-128-H.md` / `ii-w9-08`.
- **Entry checks:** EC; ENTRY-W9; deps II-W9-01..07 (MP:3090) plus AC-14-RECORD (MP:3456, 3458); the package plan may be prepared earlier, but acceptance waits for the closure order; II-AC-01..13 accepted and the independent AC-14 component accepted before the decision (MP:3102, 3116); gate certifier named in the ticket (DEC-10); GATE-INTELLIGENCE-CONSUME is not a prerequisite edge into this package (MP:139).
- **Objective:** Execute only the final authorized decision sequence in MP section 5.1 (MP:3082); bind consumer scope to the exact certified candidate and accepted criteria (MP:3094).
- **Deliverables / evidence:** Operator/authorized certifier gate record, AC-14 completion and W9-08 acceptance record; formal W9 closure belongs only to EXIT-W9 (MP:3098, 3112).
- **Acceptance criteria:** (1) All mandatory acceptance rows met and recorded at the exact SHA (MP:3100). (2) AC-01..13 and the independent AC-14 component precede the decision; the gate record completes the remaining AC-14 and W9-08 (MP:3102). (3) Negative: reject self-dependency, missing mandatory evidence, an unapproved gate and an unrestricted production readiness claim (MP:3104). (4) Independent qualification/authorized decision with the locked W1 protocol, no implementer self-assessment (MP:3106). (5) No unilateral gate decision, live admission, global FRZ promotion or rewrite of historical evidence (MP:3096).
- **Traceability:** II-OPR-07, II-AC-14 (MP:3084); atomic: none direct (MP:3114); AC-14 row MP:3251; gate row MP:3237; SFX-P5+ gating (MP:103).
- **Write-set:** Bound by W1-07 refinement record (MP:3118). Candidate owner areas (UNVERIFIED): SFX/SEF consumer dependencies, IIAC, separate PROD-Q admission (MP:3088). Documentation/record only; no product code.
- **Verification:** VAL; closure-order checks against MP:3458 (record exists, SHA matches the dossier, AC rows accepted); independence: Operator / authorized certifier decides, not the implementer; reviewer checks record consistency.
- **Agents and authority:** Operator / authorized certifier owns the decision and record (MP:3086, 3237); agents prepare the record text only; push/PR/merge human; publication 2 (decision record SHA, DEC-09); EXIT-W9 written afterwards by the Operator.
- **Exclusions / Rollback / Escalation / Lane:** exclusions MP:3096; rollback: withhold or revoke adoption via an authorized decision, never rewrite historical evidence (MP:3110); extra triggers: any missing AC row, an attempt to open the gate before the sequence, any production readiness claim; lane: last.

## Gate tickets

Documentation-only decision records. No product path is touched, so no File Exchange SPEC is needed unless a product path appears (DEC-20 analogy; UNVERIFIED for these tickets). Each ticket is scaffolded from its reserved number (re-check free at scaffold time; existing tickets seen under `governance/tickets/` at 2026-12-04 are T-IGX-100-A..103-A plus 104-A and 105-A from other roadmaps in the 1xx range; hence the IX block is 120..130, hub section 10). Each has its own plan file `governance/tickets/plans/PLAN_T-IGX-130-<L>.md`, digest and Operator `Approved` line. A gate decision never replaces ticket approval (MP:156). The Operator is the sole opening authority; the MP section 8 owner assembles and attests the evidence (T-IGX-079-G:31); independent verification of the evidence set by `independent-quality-auditor` in a fresh session (DEC-10). "Qualified wave" and "integrated wave evidence" are undefined in MP (MP:156); the template and thresholds come from W1-07 (DEC-15).

### T-IGX-130-D — GATE-II-ADAPTIVE decision record

- **File / plan / slug:** `governance/tickets/T-IGX-130-D.md` / `governance/tickets/plans/PLAN_T-IGX-130-D.md` / worktree slug `ii-gate-adaptive` (documentation branch; slug convention for gate tickets UNVERIFIED).
- **Preconditions:** EXIT-W5, EXIT-W6, EXIT-W7 recorded (MP:3450); producing packages W5-07, W6-08, W7-06 accepted (MP:3235); no GATE-II-* is a prerequisite of a package producing it (MP:156).
- **Evidence owner:** Tools / Verification / AHI (MP:3235) assembles and attests tool, recovery, verification and adaptation evidence; acceptance rows II-AC-05 through II-AC-08 (MP:3235; rows MP:3242-3245).
- **Evidence set:** per-package acceptance records and exact source SHA for W5-01..07, W6-01..08, W7-01..06; integrated wave evidence per the W1-07 template; any cross-wave edge evidence (W3-04 for W6-04, W4-05 for W6-07); independent verification report.
- **Decision and consequences:** Operator records the open/not-open decision with date and exact scope. Open: ENTRY-W8 (MP:3443) is satisfied. Before W8-01 the Operator separately decides any environment-freeze question for distributed infrastructure (DEC-07, T-IGX-079-G:35) and the orchestrator rechecks II-FIND-11/12 (DEC-08). Not open: W8 stays closed; findings go back to the producing package tickets.
- **Verification:** VAL; independent verification of the evidence set; no capability certification is implied ("Allows W8", not a certificate, by analogy to MP:3232-3233 wording; for ADAPTIVE the MP column states acceptance rows only).
- **Escalation triggers:** any package accepted without independent audit; missing AC evidence; any attempt to open the gate by an agent; conflict between the section 8 owner and the acting Operator record.

### T-IGX-130-E — GATE-II-ENTERPRISE decision record

- **File / plan / slug:** `governance/tickets/T-IGX-130-E.md` / `governance/tickets/plans/PLAN_T-IGX-130-E.md` / `ii-gate-enterprise`.
- **Preconditions:** EXIT-W8 recorded (MP:3451, 3444); W8-08 accepted (MP:3236); the Operator freeze decision (DEC-07) taken earlier and recorded.
- **Evidence owner:** Capacity / Security / Execution (MP:3236) assembles and attests distributed, isolation, durability and regression evidence; acceptance rows II-AC-09 and II-AC-10 (MP:3236). II-AC-10 also requires W9-04, which runs after this gate (MP:3247; Open items 3), so the gate evidence covers the W8 portion and records W9-04 as pending.
- **Evidence set:** acceptance records for W8-01..08 with exact SHA; real distributed proof on the declared infrastructure; W8-08 exact-SHA recertification; independent verification report.
- **Decision and consequences:** Operator records open/not-open. Open: ENTRY-W9 (MP:3445) satisfied; custody/certifier parties for W9 tickets are named before each Approved line. Not open: W9 stays closed.
- **Verification:** VAL; independent verification of the evidence set.
- **Escalation triggers:** process-local evidence offered as distributed proof; unresolved II-FIND-11/12 affecting W8-07; any security regression open (MP:2648); agent attempt to open the gate.

### T-IGX-130-F — GATE-INTELLIGENCE-CONSUME decision record

- **File / plan / slug:** `governance/tickets/T-IGX-130-F.md` / `governance/tickets/plans/PLAN_T-IGX-130-F.md` / `ii-gate-consume`.
- **Nature:** the authorized consumer-gate decision record, produced by the W9 closure order; it is not a precondition of II-W9-08 as an edge (MP:139, 3237) but AC-14-RECORD, which follows the decision, is required by W9-08 (MP:3458). The split of the record between this ticket and T-IGX-128-H (W9-08) is fixed by the brief, not by MP (Open items 6).
- **Authority:** Operator / authorized certifier (MP:3237; "authorized consumer-gate decision", MP:134); program acceptance owner for AC-01..13 (MP:3238-3250; identity UNKNOWN). The gate means scoped consumer readiness, not unrestricted production admission (MP:126); it gates SFX-P5+ after W0-06 adoption (MP:103).
- **Closure order (MP:3458; MP:128-139) with owners and artifacts:**
  1. W9-01..07 accepted (tickets T-IGX-128-A..G; MP:3452).
  2. AC-01..13 accepted (AC-01..13-ACCEPTED; Program acceptance owner; MP:3238-3250, 3452).
  3. AC-14 independent component accepted (AC-14-INDEPENDENT = W9-05 and W9-06 records; MP:3453).
  4. Gate decision (GATE-DECISION; Operator / authorized certifier; MP:3454).
  5. Record written (GATE-INTELLIGENCE-CONSUME; AC-14-RECORD; MP:3455-3456): this ticket's record; completes the remainder of II-AC-14 and, with T-IGX-128-H acceptance, II-W9-08.
  6. W9-08 accepted (needs AC-14-RECORD, MP:3458).
  7. EXIT-W9 recorded by the Operator (DEC-09; MP:3446).
- **Hard rules:** no step is skipped or reordered; AC-14 independent evidence is never self-certified (MP:2978, 3020); never rewrite historical evidence (MP:3110); never claim unrestricted production readiness (MP:3104); historical PASS is not fresh evidence.
- **Publication:** two publications, W9-07 dossier SHA first, then the decision-record SHA after the decision (DEC-09); pushes human only.
- **Verification:** VAL; checks that the record references the exact candidate SHA, the dossier SHA, each AC acceptance and the independent AC-14 component; independent reviewer for record consistency.
- **Escalation triggers:** any AC row not accepted; independent party not named or not independent; candidate SHA drift between dossier and record; request to open SFX-P5+ without the separate W0-06 adoption and SEF adoption (MP:103, 104).

## Open items

Items 2, 3, 6 (AC attribution, AC-10 across GATE-II-ENTERPRISE, 130-F versus W9-08) and G6/routing/record-location items are resolved by HUB DEC-22..DEC-29 (see Conventions); package-level notes on them are superseded.

1. **Line-cite drift:** RESOLVED; HUB cites were renumbered +1 on 2026-12-04 (MP section 12 table MP:3421-3456, closure paragraph MP:3458).
2. **Package versus section 8 mismatch:** several packages state a "final acceptance" that the section 8 AC rows do not list: W6-06 (AC-02, AC-12), W7-03 (AC-09), W7-04 (AC-11), W8-01 (AC-07, AC-11), W8-02 (AC-07), W8-03 (AC-07, AC-10 listed only for W8-01/02), W8-04 (AC-08, AC-10), W8-05 (AC-05), W8-06 (AC-07), W8-07 (AC-01, 02, 04, 06, 09, 11), W8-08 (AC-13), W9-03 (AC rows 02, 07, 08, 09, 10, 12), W9-06 (AC-08, 09, 13). Package fields are cited as given; W1-07 must state which rows each package evidences.
3. **GATE-II-ENTERPRISE versus AC-10:** MP:3236 lists II-AC-09 and II-AC-10 as the gate's acceptance, but the AC-10 row requires W9-04 (MP:3247), which runs after the gate. How the gate treats AC-10 is unstated.
4. **Proper authority unnamed:** MP names no accepting authority for W6-W8 package acceptance ("evidence reviewed by proper authority"); promotion authority (W7-06), approval authority (W7-05, W7-03 custody holder), infrastructure authority (W8-01), background-work approval (W8-06), security owner (W8-04/05) and all W9 independent parties are UNKNOWN until named in tickets (DEC-10).
5. **DEC-06 and DEC-05 content:** the "relevant earlier mechanisms" for W6 entry and the W7 "required telemetry" outputs are not listed anywhere yet; both depend on W1-07 and the Operator.
6. **T-IGX-130-F versus T-IGX-128-H:** MP:3237 says the gate record is produced by II-W9-08, while the brief reserves T-IGX-130-F for the decision record and T-IGX-128-H for W9-08. The exact division of the record and acceptance artifacts is not stated in MP.
7. **EXIT-W9 and Program acceptance owner identities:** EXIT-W9 owner Operator is the DEC-09 default, not an MP statement; the Program acceptance owner of AC-01..14 is unnamed (MP:3238-3251).
8. **Environment freeze outcome (DEC-07):** whether real distributed infrastructure (W8-01, W9-04) is possible inside the freeze is an orchestrator inference; the Operator's decision and the W1-07 definition of "required infrastructure" are pending.
9. **G6 applicability:** G6 is not referenced in MP:1860-3464; whether any W6-W9 package or gate ticket needs a G6 pass is UNKNOWN (DEC-10).
10. **Verifier arguments and gate-ticket details:** exact arguments of `verify_plan_approval.py` and `verify_ticket_lifecycle.py`, the worktree slug convention for gate tickets, and whether gate tickets need a File Exchange SPEC were not verified.
11. **Ticket reservations:** only a listing of `governance/tickets/` was checked (no 109-114 files); plan files and File Exchange SPEC IDs not checked, and no SPEC names any II-W* ID (hub section 2).
12. **Ticket-time re-verification:** W7-01, W8-01 and W9-01 whole-prior-wave dependencies are read as package edges only (DEC-16, pending amendment); the 17 fault classes and six families (W9-03) are not enumerated in the cited MP lines, so their enumeration comes from W1-07.
