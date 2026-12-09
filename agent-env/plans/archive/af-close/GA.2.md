# GA.2 — independent RW-PLAN-AUDIT: audit plan

## Context

Gate GA (SCOPE) needs a fresh independent session for `T-AF2-RW-PLAN-AUDIT` (REV-MASTER RM-03). The node is PARTIAL:
only a structural RM-03 PASS at `ebe45c269`; the checker prints `RW_PLAN_AUDIT=NOT_PERFORMED`.
This session authored and reviewed neither the RW plan, the K0.x tasks nor any K1 plan.
Intended path was `agent-env/plans/af-close/GA.2.md`; plan mode allows only this file.

Planning survey (not findings): HEAD = `aabd3925c` on `development`. Read-only run of
`verify_rw_plan_phase_check3.py`: PLAN_STRUCTURE=PASS, 39/39, RED_FIRST_EVIDENCE=COMPLETE, audit NOT_PERFORMED.

## Rules

- Every audited file is read at the pin (`git show aabd3925c:<path>`); siblings may move `development`.
  Report HEAD at start and end.
- Writes only under `.tmp/session/arch-freeze/close/GA.2/`: `AUDIT_REPORT.md` plus working extracts in `work/`.
  No tracked edits, commits, branches or ticket. `build_rw_plan.py` is never run through `main()` (it writes);
  Python runs with `-B`.
- Own recomputation first. The 2026-11-24 PASS, the checker output, K0.4 `WORKLIST.md`, K1 plans and GA.1 results
  are not evidence; WORKLIST is opened only after my findings are drafted, to test the no-truncated-scheduling criterion.
- No subagent decides a verdict. No polling.

## Sources

- Audited: `RW_PLAN.md`, `rw_plan.v1.json` (folder `docs/project/maintainers/qualification/arch_freeze_program/`).
- Criteria: `continuation/RW_PLAN_AUDIT_{PREP_DOSSIER,EVIDENCE_INDEX,STATUS}.md`; MEP-AF2 v2.1 (§0g, F, G, J, K, N,
  Appendix Z row at L831, V5.2–V5.3, V6); `WP12_DAG.md`, `WP12_TICKETS_DRAFT.md`, `WP12_OPEN_QUESTIONS.md`.
- Reference: `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, FRZ checklist, `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md`,
  operator decision register, SHA ladder, node ledger, `known_red_register.v1.json`.
- Red-first: `continuation/RED_FIRST_*`, `RED_FIRST_V5_RED_CLASSES_{DECISION,PACKET}.md`, per-row evidence refs.
- Mechanics: `scripts/governance/{build_rw_plan,verify_rw_plan_phase_check3}.py`, `governance/tickets/` (+ `plans/`).
- Orchestration (consistency only): AF-CLOSE master plan §3–§6.

## Criteria and method

| Id | Criterion | Method | Fail severity |
|----|-----------|--------|---------------|
| C1 | Inventory = matrix CODE_FIX set | Own parser over Appendix A (not importing the builder); also search other columns/appendices for CODE_FIX; diff ids, tickets, NT ids, regression text; explain 35/39 and L66/DP-36 tracks | BLOCKER missing row; HIGH wrong field |
| C2 | Every OPEN FRZ row covered or excluded with reason | Count OPEN rows in matrix; classify: in inventory / other named node (PROMOTE, W8, Path B) / unowned. Reverse: PASS rows still listed CODE_FIX | HIGH unowned OPEN; MED status contradiction |
| C3 | Every FIND-AF2-01..23 covered or excluded | Take list from MEP §F and gap register; map each to ticket/node in RW plan, DAG or tickets | HIGH uncovered BLOCKER/HIGH finding; else MED |
| C4 | MEP §G duties: overlap matrix for every train ticket, merge order, one explicit NT per CODE_FIX, regression scope per ticket; RW-TENANT/SUPPLY/TRUST/RUNTIME/RECOVERY/GATES/TYP/DEPS present | Line-by-line against §G; NT definitions must exist and name a testable mechanism (`NEG-0`/`NEG-P` checked separately) | HIGH |
| C5 | Strict phase check 3 (RM-03) + the "18 CODE_FIX" regression mapping (FIND-AF2-23) | Independent recomputation, then compare with checker; list checker blind spots (e.g. accepted statuses, gate-extension exemption); identify the 18 or report them untraceable | BLOCKER if strict result differs |
| C6 | Ownership | Each owner ticket exists, has a plan, and its scope names the row; the 3 null-owner rows and 6 audit-flag conflicts have a real owner node in the DAG; V6/D-2 absorbed tickets | HIGH |
| C7 | Dependencies and order | `dependencies`, `lane_order`, `serialization_pairs`, `overlap_hotspots` vs DAG predecessors: cycles, tickets absent from lanes or vice versa, W2 preds, SCOPE preds; hotspot tickets all serialized | HIGH cycle/missing hard edge; MED otherwise |
| C8 | Red-first | Per row (39): prefix SHA exists and is ancestor of pin; evidence ref resolves to tracked content naming the exact test node and FRZ mechanism (V5.2); "gate already red", ERROR-only or exit code alone rejected; recovery path V5.3; 5 OUT + 1 LATER_WAVE match the Operator decision text and are cited; checker constants match | BLOCKER invented/unauthorised OUT; HIGH row without V5.2-grade evidence |
| C9 | Consistency with V6 (development as train) | Find train-branch assumptions (`g2_entry_conditions`, `implementation_disposition`, notes, `execution_sha`, G2/FCS/M3 wording); V6.3 pre-G2 items (scripts/.github, FRZ-FRZ-10 owner at W5/W8) fit before G2 | HIGH if it would schedule wrong work; MED stale text |
| C10 | No scheduling from `ticket_write_sets` | Confirm the `[:80]` cut, count capped lists and recompute dropped paths; check whether overlap matrix, hotspots or any tracked scheduler/doc depends on them; recompute overlaps from the full scan and list missed ones | HIGH if used or presented as complete write sets |
| C11 | Integrity | md vs json agreement, `execution_sha`/`generated_at`, SOURCES.sha256, ledger vs status vs index wording | MED / LOW |

## Verdict rule

`RW_PLAN_AUDIT_PASS` only with zero open BLOCKER and HIGH findings; otherwise `RW_PLAN_AUDIT_FAIL`.
MED/LOW are listed and do not block. The verdict covers the plan only: it does not record SCOPE, G2 or any ledger change.

## Report

`.tmp/session/arch-freeze/close/GA.2/AUDIT_REPORT.md` (English): pin and independence statement, verdict, per-criterion
result with counts, findings `SEVERITY | file:line | issue | fix`, coverage tables (39 rows, OPEN FRZ, FIND-AF2),
commands run, not-verified list.

## Verification

Each finding cites a line at the pin and is reproducible from a listed command. Before and after:
`git rev-parse HEAD`, `git status --porcelain` (no tracked change by this session).

## Open points (defaults apply unless AMEND)

1. Red-first is verified from recorded evidence and git objects; no pytest replay and no worktree.
2. Verdict threshold as above (any HIGH fails).
