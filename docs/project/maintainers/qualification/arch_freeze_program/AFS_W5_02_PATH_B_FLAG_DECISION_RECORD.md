# AFS-W5-02 Path-B flag record - Operator decision record (PT-PB, T-IGX-053-C)

**Status: DECIDED (OD-AF-24).** The Operator approved this proposal as written (chat "tak", 2026-12-16; record [`operator_decisions/OD-AF-24-PATH-B-FLAGS-2026-12-16.md`](operator_decisions/OD-AF-24-PATH-B-FLAGS-2026-12-16.md)). This record itself changes no FRZ row, no checklist cell, no test data and no gate; the decision is applied by the separate items of section 6. Re-flagging or ratifying is a gate-meaning change (C-DEC, DP-60): reserved to the Operator.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-02; X-1; N4).

## 1. Basis

- 33 FRZ rows carry `path_b = B` in `tests/qualification/roadmap_replay_x/_frz_rows.py` (FRZ-SEC-01..10, FRZ-REL-01..11, FRZ-PRD-01..12; all `PATH_B_LIVE_NA_WITH_EVIDENCE`). Only 5 are Path B on checklist L66: FRZ-PRD-01, FRZ-PRD-02, and the live parts of FRZ-PRD-03, FRZ-PRD-08, FRZ-SEC-04 (matrix Appendix B; spec X-1).
- DS-4 DP-34/DP-35 and OD-REM-06 classify Path B as live scope only; OD-AF-18 sets live provider qualification of E2B/Modal/Daytona to `NOT_CLAIMED` (SEC-05/06 are not Path B rows).
- Matrix Appendix B: "Path B never holds a tenant, fail-closed, contract or execution-protection obligation". Appendix D lists 38 rows protected from a whole-row Path-B move, which includes 28 of these 33 rows.
- Existing record `continuation/PT_PB_AUTONOMY_DISPOSITION.md` (WP12-Q15 option A, 2026-11-24) was an orchestrator choice. It is not an Operator ratification (WP12-Q15: "not delegated") and does not satisfy this item.
- Limit: no repository file enumerates "the 20 architecture rows" (WP12-Q15 gives only the count). This draft therefore classifies all 33 rows; the 20 are a subset of the 28 rows proposed for re-flag. The Operator may name the 20 if a different set was meant.
- Evidence level: static reading of the matrix, the checklist-derived Appendix B/D and the replay row data. No gate or test was run. FCS is LOCKED at `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` (OD-AF-13, AFS-W4-04).

## 2. Hard rule check (current flags)

Rows now on B that violate "no tenant, fail-closed, contract or execution-protection row on Path B":

| Class | Rows currently flagged B |
| --- | --- |
| Tenant | FRZ-SEC-01, FRZ-SEC-08 |
| Fail-closed | FRZ-PRD-03, FRZ-SEC-04, FRZ-PRD-08 (bypass = 0), FRZ-REL-10 |
| Contract (provider/plugin trust, typed failure) | FRZ-SEC-06, FRZ-REL-06 |
| Execution protection (timeout, retry, idempotency, cancellation, bounds, sandbox, secrets) | FRZ-REL-01..05, FRZ-REL-07..09, FRZ-REL-11, FRZ-SEC-02, FRZ-SEC-03, FRZ-SEC-05 |

Result: 31 of the 33 rows fall in these classes or are protected by Appendix D; only FRZ-PRD-01 and FRZ-PRD-02 have no architecture part. The proposal below leaves no such row on whole-row B.

## 3. Per-row proposal

Proposed flag values: `B` (ratify, live scope only), `A` (re-flag to architecture), `A+B-live` (re-flag the row to A; its live part stays tracked as a named PROD-Q sub-obligation, not as a Path-B row flag).

| Row | Requirement | Proposal | Evidence |
| --- | --- | --- | --- |
| FRZ-PRD-01 | production qualification independent of lab/harness | RATIFY B | Appendix B: no architecture part; checklist L66; DP-35 |
| FRZ-PRD-02 | provider/plugin qualification enforced | RATIFY B | Appendix B: live provider qualification only; EBH-5/6 stay in RPL rows; L66 |
| FRZ-PRD-03 | unsupported production config fails closed | RE-FLAG A+B-live | fail-closed rule; A part: STRICT negative test (PT-FC2/FC3); live operator profile is B; Appendix B |
| FRZ-PRD-08 | production-only bypass = 0 | RE-FLAG A+B-live | execution-protection rule; A part: gate (PT-WF, PT-G01); live environment verification is B |
| FRZ-SEC-04 | production auth bypass = 0 | RE-FLAG A+B-live | fail-closed rule; A part: auth bypass = 0 in code and composition; live IdP is B (X-1) |
| FRZ-SEC-01 | tenant isolation proven | RE-FLAG A | tenant rule; TENANT-X; Appendix D protected |
| FRZ-SEC-02 | secret references / late resolution | RE-FLAG A | execution protection; PDC-X D6; Appendix D |
| FRZ-SEC-03 | raw secrets do not cross layers | RE-FLAG A | execution protection; PDC-X D6; Appendix D |
| FRZ-SEC-05 | sandbox/isolation boundaries | RE-FLAG A+B-live | A: admission, isolation, logical egress gates at M3; live E2B/Modal/Daytona strength NOT_CLAIMED (OD-AF-18) |
| FRZ-SEC-06 | provider/plugin trust | RE-FLAG A+B-live | contract rule; plugin admission mandatory (PDC-D6-R016); live provider qualification NOT_CLAIMED (OD-AF-18) |
| FRZ-SEC-07 | security claim bounded by threat model | RE-FLAG A | documentation obligation; PDC-P5-DOC; Appendix D |
| FRZ-SEC-08 | sensitive/tenant data propagation explicit | RE-FLAG A | tenant rule; Appendix D |
| FRZ-SEC-09 | retention/deletion/redaction responsibility | RE-FLAG A+B-live | A/B chain row (Appendix B); owner UNASSIGNED, Operator to assign |
| FRZ-SEC-10 | platform vs infrastructure responsibility explicit | RE-FLAG A | documentation obligation; PDC-P5-DOC |
| FRZ-REL-01 | timeout ownership | RE-FLAG A | execution protection; TOOL-LIFE-X; PDC-X D3 |
| FRZ-REL-02 | retry ownership | RE-FLAG A | execution protection; PDC-X D7 |
| FRZ-REL-03 | idempotency ownership | RE-FLAG A+B-live | A/B chain row; execution protection |
| FRZ-REL-04 | cancellation propagation | RE-FLAG A | execution protection; HARNESS-W4 |
| FRZ-REL-05 | external operation termination | RE-FLAG A+B-live | A/B chain row; execution protection |
| FRZ-REL-06 | provider failure typed | RE-FLAG A | contract rule; PDC-X D3/D4 |
| FRZ-REL-07 | no hidden infinite retry/fallback | RE-FLAG A | execution protection; PDC-X D3/D7 |
| FRZ-REL-08 | bounded concurrency, work admission | RE-FLAG A+B-live | A/B chain row; execution protection; HARNESS-W4 |
| FRZ-REL-09 | queue/backpressure/overload | RE-FLAG A+B-live | A/B chain row; execution protection |
| FRZ-REL-10 | resource saturation reject/degrade/fail-closed | RE-FLAG A+B-live | A/B chain row; fail-closed rule |
| FRZ-REL-11 | throttling cannot create unbounded retry/bypass | RE-FLAG A+B-live | A/B chain row; execution protection |
| FRZ-PRD-04 | startup lifecycle | RE-FLAG A+B-live | A/B chain row; PDC-X D4 |
| FRZ-PRD-05 | shutdown/resource cleanup | RE-FLAG A | architecture; tagged but no live sub-row (Appendix B) |
| FRZ-PRD-06 | degraded behavior explicit | RE-FLAG A | architecture; Appendix D |
| FRZ-PRD-07 | strict vs lab semantics separated | RE-FLAG A | contract/architecture; Appendix D (hide-risk row) |
| FRZ-PRD-09 | health/readiness/degraded semantics | RE-FLAG A | architecture; PDC-X D4 |
| FRZ-PRD-10 | failures operator-visible and actionable | RE-FLAG A | architecture; PROD-Q D4 contribution |
| FRZ-PRD-11 | capacity/overload bounded | RE-FLAG A+B-live | A/B chain row; owner UNASSIGNED |
| FRZ-PRD-12 | operational recovery procedure explicit | RE-FLAG A+B-live | A/B chain row; owner UNASSIGNED |

## 4. Counts

Tally from section 3: ratify B = 2; A+B-live = 15 (PRD-03, PRD-04, PRD-08, PRD-11, PRD-12, SEC-04, SEC-05, SEC-06, SEC-09, REL-03, REL-05, REL-08, REL-09, REL-10, REL-11); A = 16 (SEC-01, 02, 03, 07, 08, 10; REL-01, 02, 04, 06, 07; PRD-05, 06, 07, 09, 10). Total 33. Whole-row B remaining: 2. Rows in hard-rule classes left on whole-row B: 0.

Consequence for the L66 set: PRD-03, PRD-08 and SEC-04 stop being whole-row B (their live parts remain open under PROD-Q per X-1); only PRD-01 and PRD-02 stay whole-row B. A wrong re-flag hides an open row (N4); the A+B-live form keeps every live obligation visible.

## 5. Proposed Operator line (one line to approve)

`Path-B flags ratified/re-flagged <date>: ratify B = FRZ-PRD-01, FRZ-PRD-02; re-flag to A (live part stays PROD-Q sub-obligation) = FRZ-PRD-03, PRD-04, PRD-08, PRD-11, PRD-12, SEC-04, SEC-05, SEC-06, SEC-09, REL-03, REL-05, REL-08, REL-09, REL-10, REL-11; re-flag to A = FRZ-SEC-01, SEC-02, SEC-03, SEC-07, SEC-08, SEC-10, REL-01, REL-02, REL-04, REL-06, REL-07, PRD-05, PRD-06, PRD-07, PRD-09, PRD-10; no tenant/fail-closed/contract/execution-protection row flagged B; per-row record <this path>@<SHA>; Operator <signature>.`

## 6. After approval (applied by separate items; not done in this record)

Apply by separate items: AFS-W5-04 (checklist A/B split, Operator-only file), the ReplayX row data and generator (`tests/qualification/roadmap_replay_x`, `scripts/qualification/generate_roadmap_replay_x_matrices.py`), and a `REG` row in the Operator decision register. Alternatives: (b) Operator names the per-row list itself; (c) leave flags (AFS-W5-04 and AFS-W7-15 stay blocked). Recommendation: this line.
