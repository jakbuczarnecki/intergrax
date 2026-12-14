# DS-3 audit (EQOA-A7-030): results

Criteria: [`CRITERIA.md`](CRITERIA.md), committed before this file. This record changes no status, register row or product code and grants no qualification PASS.

| Field | Value |
| --- | --- |
| Pinned SHA | `2765679a5e4e388e7de27a083a99325bbfc08d89` (`origin/development`) |
| Auditor | separate AI agent session, not the producer (no personal data) |
| Date | 2026-12-14 |
| **Verdict** | **CONDITIONAL**: C-1, C-2, F8, F-05 and C0 are met at the pin; one administrative condition (C-4, disclosure addendum) is open; F-03 and F-04 are out of reach of a code audit |

## Independence and its limits

I produced none of the audited material: I wrote none of the corrections, the earlier audits or the closure record, and changed no product code or test. Limits: same model family as other sessions of this campaign (some of which wrote or reviewed TOOL-LIFE-X material); the Operator decision OPD-09 appointed me but sets no result; prior audit records (AUD-TOOLLIFE, AUD-TOOLLIFE2, ECS-S5-34 reviews) were read as claims and only their commands were re-run; I did not look for the original "external review" outside the repository.

## Result per criterion

| ID | Result | Evidence |
| --- | --- | --- |
| G1 | PASS | pin is the `origin/development` tip at start; baseline `1548640708c8` is an ancestor (exit 0) |
| G2 | PASS | `ec105a789` (T-IGX-030-A) is an ancestor of the pin, not of the baseline. It changes the expectations of four tests from TIMEOUT / VALIDATION_ERROR / thread-pool message to ABANDONED / "abandoned", adds UNCERTAIN ledger asserts and a new replay-block test. No skip or xfail in the file at the pin. Later edits (`d1ca6f560`: deterministic overlap, bounded waits; `8880aa57a`: operation identity on claim, new fail-closed conflict test) weaken nothing. Caveat: the semantic change (ABANDONED supersedes TIMEOUT) rests on OD-TLX-A/C, which I did not re-decide |
| G3 | PASS | `test_tools_side_effect_safety.py`: 38 passed, exit 0 |
| G4 | PASS | `683f95572` (and `bcfbadb62`) make the F3 parent-cancel test event-driven; both are ancestors of the pin, not of the baseline |
| G5 | PASS | `uv run --extra mcp pytest tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py`: 5 passed, exit 0, whole module in order. One run only (the original failure was 2 of 2 in order; AUD-TOOLLIFE2 recorded 3 of 3 green; I did not repeat) |
| G6 | PASS | the 12 files exist; `uv run --extra mcp pytest <12 files>`: 67 passed (67/67), exit 0, 74 s |
| G7 | PASS | `f5c933097` is a direct child of `76a98cb3f` and adds only the TOOL-LIFE-X P0 record, which lists `76a98cb3f` as START_HEAD/audit SHA. `76a98cb3f` is the SKILL-X publication commit (docs only). Citing it as "the P0 SHA" confuses the start head with the record commit: documentation slip (F-05), no evidence effect; the product tree is identical at both |
| G8 | PASS | `30f67c94a` (T-IGX-030-C, terminalise the record on `pool.submit` failure without boundary) is an ancestor of the pin and not of the AUD-TOOLLIFE2 audited SHA (that SHA is not on `development`). `test_tool_life_x_c0_no_boundary_submit_failure_terminal.py`: 6 passed, exit 0. F-11/C0 is closed at the pin for the case that file covers (the durable SQLite variant was not separately run) |
| G9 | PASS with limit | `invoker.py` changed 12 times since the baseline (5df074fcb, 30f67c94a, 0fc41e733, 9f0a95836, f3ae49ef4, 02f3d12ac, 202c4e8b8, 9c43199e9, 3999a1ce9, d1a42578c, ce1d02775, 008513a0e). The G3, G6 and G8 files ran against the current `invoker.py`, so the drift is covered by execution for the paths they reach. I did not read each diff, did not mutate-test and did not run the other invoker dependents (waves A-E, L3-R1..R10, TL11 modules). ECS-S5-34 V3 covered part of the drift up to `202c4e8b8`; later changes (P16, P21, P25, P37, AFS P23) are covered only by my runs |
| G10 | PASS | no Operator-mode run was needed: every check was a named file, 5 pytest runs, the longest 74 s. Needing Operator mode and not run: a family or tier requalification (PT-Q08 / RA-1 as W6 requalification), the other invoker dependents, Docker PostgreSQL L3 (C10/C15 freeze). The DS-3 re-audit itself did not need the AR-54 / PT-Q08 go |
| G11 | see below | |

## G11: open items

`gh pr list --state open` showed only PR 866 (`development`, "sync"). I found no open PR for ECS-S5-42-P39 or ECS-S5-39-OPP and could not read their diffs. By what they could affect:
- P39 (changes `invoker.py`): could invalidate G3, G6, G8 and G9 (all results are valid at the pin only). If it merges, rerun the three test sets at the new SHA; it could also change the C0 terminalisation path.
- ECS-S5-39-OPP (LKW operation profile): none of the test files I ran is about an LKW profile (transitive imports not checked); I expect G2-G8 unaffected, but G9 needs the same rerun if the profile reaches the invoker.
- Neither can affect G1, G7 or the non-code conclusions (F-03, F-04, C-4).

## Defects and conditions

- C-4 / F-13 (open, administrative): `TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` has no disclosure addendum (no mention of `a5f813a2c`, of the four tests red from Batch C to the baseline, or that "63 passed" holds only at `60a3ad53b`), and `test_tools_side_effect_safety.py` is not recorded in the standing mandatory L2 inventory. Needs an ordinary documentation change, not made here.
- F-12 (LOW, open): the "17-module" L3/TL11 set is not enumerated; I did not run it.
- F-07 (pytest not exiting): not observed in my runs. F-08 (stale status wording): not re-checked.
- No new product defect found.

## What this audit does NOT establish

- F-03 (no external review artifact) and F-04 (exit criteria 7/8 narrowed through OD-EC7): neither resolved nor waived.
- The L3/TL11 set, waves A-E, Redis variants, Docker PostgreSQL L3, the durable SQLite variant of C0, process exit with a hung worker (R-2).
- Any roadmap label, FRZ row or IIAC record, or the status "CLOSED - INDEPENDENTLY ACCEPTED"; whether ABANDONED instead of TIMEOUT is the right contract (taken from OD-TLX-A/C).
- Stability under repetition (one run each) and behaviour under mutation.
- PT-Q08 / RA-1 requalification.

## Proposed state of B:EQOA-A7-030 (proposal only, nothing changed)

| Item | Proposal |
| --- | --- |
| DS-3 | re-audit performed at the pin; scope C-1, C-2, F8, F-05 met; CONDITIONAL on C-4 and on a rerun if P39 changes `invoker.py` |
| SSOT-D3 | stays `EXACT_BLOCKED`: the independent audit record now exists, but acceptance of the scoped operator decision is Operator-reserved |
| F-03 | stays `EXACT_BLOCKED`, unchanged by this audit |
| F-04 | stays `EXACT_BLOCKED`, unchanged; plan text is Operator-governed |

Row overall: remains `PARTIALLY_CLOSED`; the register may cite this record for DS-3.
