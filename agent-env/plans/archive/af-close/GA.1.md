# Plan: GA.1 phase-check 3 rerun (AF-CLOSE gate GA, qualification run)

Target path asked by the task: `agent-env/plans/af-close/GA.1.md`. Plan mode allows only this file; after
`GO GA.1` a copy goes to that path.

## Context

Gate SCOPE needs GA.1 (this run), GA.2 (independent RW-PLAN-AUDIT) and GA.3 (recording). GA.1 reruns WP-12
phase check 3 at `aabd3925c`, with the T-AF2-RED-CLASSES decision applied, and classifies every non-PASS line.
It sets no gate and is not an audit.

## Findings from planning (read-only)

- `scripts/governance/verify_rw_plan_phase_check3.py` takes no arguments. It reads `rw_plan.v1.json` and
  matrix Appendix A (through `build_rw_plan.py`). It **never reads `RW_PLAN.md`** and compares only owners and
  the FRZ id set with the matrix. `RW_PLAN.md` and the other JSON fields need a separate cross-check.
- "SCOPE checker" = the same script (no other file in `scripts/` prints these three keys; ledger L21, L151).
- `RW_PLAN_AUDIT=NOT_PERFORMED` is hardcoded (L382-383, L415). It stays after GA.2 too, so GA.3 must cite the
  GA.2 record, not this line.
- RED-CLASSES is already applied in the tracked JSON and validator (`a61eeaedf`). No overlay is needed.
- No diff in the script, builder, its test, `RW_PLAN.md`, JSON or matrix over `646e63953..aabd3925c`.
- Suspected, to confirm in the run: `build_rw_plan.py` L265 preserves only `RED_AT_PREFIX` and
  `RED_FIRST_UNREPRODUCIBLE`, so regeneration would reset the six dispositioned rows to `EVIDENCE_MISSING`.

## Read scope

Script, `build_rw_plan.py`, `RW_PLAN.md`, `rw_plan.v1.json`, FRZ matrix, `RED_FIRST_V5_RED_CLASSES_DECISION.md`,
node ledger (SCOPE, RW-PLAN-AUDIT, RED-CLASSES rows), MEP-AF2 section F row L831, V5.2 and V6,
`RW_PLAN_AUDIT_STATUS.md`, `SCOPE_PREDECESSOR_INDEX.md`, WP-12 DAG row L91, `governance/tickets/plans/`
(input of the in-memory build only).

## Write set

`.tmp/proof/af-ga1/<run>/` only (`<run>` = UTC `yyyymmddThhmmssZ`). No tracked edits, no commit. Never call
`build_rw_plan.py` as a script: its `main()` rewrites tracked files.

## Steps and commands (Git Bash, repo root; each command and exit code goes to `commands.txt`)

1. **Pin check** -> `pin.txt`: `git rev-parse HEAD`, `git symbolic-ref HEAD`,
   `git merge-base --is-ancestor aabd3925c HEAD`, `git status --porcelain -- <inputs>`,
   `git rev-parse aabd3925c:<path>` per input.
2. **Hermetic export**, so other sessions in the shared checkout cannot change the inputs:
   `git archive aabd3925c -- <2 scripts> <RW_PLAN.md> <rw_plan.v1.json> <matrix> governance/tickets/plans | tar -x -C <run>/pin`
3. **Checker at the pin** -> `phase_check3.stdout.txt`, `.stderr.txt`, exit code:
   `uv run --frozen --no-sync python -B <run>/pin/scripts/governance/verify_rw_plan_phase_check3.py`
   If HEAD is `aabd3925c` and the inputs are clean, run the tracked script the same way and diff both outputs.
4. **Supplementary cross-check** -> `<run>/crosscheck.py` (imports from `pin/`, writes only to `<run>`), run the
   same way -> `crosscheck.txt`. Labelled as outside the mechanical checker:
   - a. matrix parse vs JSON: id set, negative test, regression scope, remediation track, owner, summary, delta findings;
   - b. in-memory `build()` vs tracked JSON, per row and per top-level field (timestamp and SHA ignored);
   - c. `RW_PLAN.md` sections 1, 2, 6 vs JSON (39 rows);
   - d. decision table vs JSON: exactly 5 `RED_FIRST_OUT` + 1 `RED_FIRST_LATER_WAVE`, historical status,
     citation `eba9bb47a`, packet path, W5/W8 nodes; the other 33 rows `RED_AT_PREFIX`;
   - e. each prefix SHA resolves to a commit; each evidence ref file exists at the pin (existence only, no
     red-first replay: that is GA.2);
   - f. list CODE_FIX rows whose negative test is only `NEG-0` or `NEG-P`. Matrix L250: `NEG-0` requires none,
     `NEG-P` is executed at M3; the checker counts both. Reported against MEP "one explicit negative test"
     (L385) as an observation, with no verdict.
5. **`GA1_RESULT.md`**: pin and blob ids; verbatim checker lines; SCOPE values (`RED_FIRST_EVIDENCE`,
   `CODE_FIX_OWNERSHIP`, `RW_PLAN_AUDIT`) compared with ledger L21/L151; classification table.
6. **Scope check**: `git status --porcelain` before and after; no new change outside `.tmp/` from this session
   (the plan copy excepted; other sessions' changes are only listed).

## Classification (every non-PASS checker line and every cross-check mismatch; each with `file:line` or SHA)

| Class | Meaning |
|---|---|
| EXPECTED | caused by GA.2 not done or by checker design |
| REAL_DEFECT | inputs, decision and checker or generator contradict each other at the pin |
| STALE_INPUT | text or pin superseded by a later dated record (e.g. train wording vs MEP App. V6, old Execution SHA) |
| OBSERVATION | question left for GA.2; no verdict here |

An unexplained line is reported as `UNCLASSIFIED` and is not forced into a class. Nothing is fixed here.

Predicted, not yet run: `PLAN_STRUCTURE=PASS`, `39/39`, `RED_FIRST_EVIDENCE=COMPLETE`,
`RW_PLAN_AUDIT=NOT_PERFORMED`, `CHECK3_STRUCTURE_GREEN=YES`, exit 0. Any difference is reported as seen.

## Tests and lock

No pytest, so the lock is not taken. If the orchestrator asks for
`tests/unit/governance/test_verify_rw_plan_phase_check3.py`: acquire through
`python D:/Projekty/_wt/_locks/_acquire.py`, run that one file, delete the lock.

## Acceptance

- Raw output and exit code captured at `aabd3925c`; blob ids recorded.
- All non-PASS lines and mismatches classified with a citation (or marked `UNCLASSIFIED`).
- The three SCOPE values recorded; checks 4a-4f each have a result.
- No tracked file edited; no SCOPE, RW-PLAN-AUDIT or G2 claim.
- End line: `DONE: GA.1 result=<PASS|FAIL counts> evidence=<path> scope_ok=yes`.

## Risks

- HEAD moves or tracked inputs get dirty: the pinned export still holds; the drift is reported.
- `uv --no-sync` fails: use `.venv/Scripts/python.exe -B` (the script is stdlib only); never sync.
