# PLAN T-IGX-115-I — PT-G01 remainder: gate gap diagnosis

Status: **FINAL FOR APPROVAL** (batch B3). Not approved. Phase: **pre-G2** (follow-on gate code under `scripts/` is held from G2). Narrowed to a **read-only diagnosis**.

## 1. Purpose and state

`WP12_DAG.md` row PT-G01 names: seam ledger and closed-world gate (TL-FIX-A S10), EBH-3 gate scan extension (A5-001/A2-009), construction gate (S9), profile parity test (S4a), direct-serving gate (S7a), AST check (S11). `T-IGX-046-H` covers only the DP-14 registry bypass gate.

- Tracked partial coverage: `scripts/maintenance/check_seam_ledger.py`, `governance/architecture/seam_ledger.yaml`, and the five tests of section 5.
- RW_PLAN names `tests/unit/architecture/test_g01_seam_ledger_closed_world.py` (A4-011) and `tests/unit/architecture/test_g01_ebh3_scan_roots.py` (A5-001); neither exists. The EBH-3 test already scans `intergrax`, `agents`, `applications` and leaves other roots uncovered on purpose.
- Definitions of S4a, S7a, S9 and S11 were not found in the tracked sources searched (search not exhaustive). A write set and gate meaning cannot be fixed, so nothing is built here.
- `T-IGX-046-F.md` carries an earlier draft scaffold for PT-G01.

## 2. FRZ rows, dependencies, phase

- FRZ rows (as `PLAN_T-IGX-046-H.md` section 2): FRZ-BND-01..03, FRZ-OWN-01, FRZ-OWN-04, FRZ-DOC-02, FRZ-DOC-04. None is promoted.
- Prerequisites DS-2, M1 (`WP12_DAG.md`); authorization AR-26. Their current state is unverified. RW_PLAN section 9 was not found to name a PT-G01 edge (unverified).
- Ordering gap: the DAG places PT-G01 before PT-WA and PT-WB, whose slices already landed. Recorded only.
- Downstream: PT-Q02, PT-S06 (`T-IGX-053-I`; wiring further gates needs its amendment). PT-G02 is separate (`T-IGX-046-G`).

## 3. Frozen write set

The first file is **new**.

```text
docs/project/maintainers/qualification/arch_freeze_program/continuation/PT-G01_GAP_DIAGNOSIS.md
governance/tickets/T-IGX-115-I.md
```

## 4. Technical contract

One row per item: S10 seam ledger and closed-world (A4-011); EBH-3 scan (A5-001, A2-009, the latter owned by PT-WA); S9 construction; S4a profile parity; S7a direct serving; S11 AST check; AB-20 (Campaign B design item, record only); the `T-IGX-046-F` scaffold.

Row fields: definition source (path and line) or `NOT_DEFINED`; tracked coverage (path); remaining gap; proposed write set (exact paths, new ones marked); proposed seeded red that fails on an assertion; whether any path is held from G2; named owner of each open decision.

The file records the HEAD SHA and the literal results of section 5. Red results are recorded, not fixed. Follow-on implementation needs an amendment of this plan (new digest) with per-gate red-first, merged before G2. PT-G01 registers nothing in the ENT manifest (`PLAN_T-IGX-043-I.md`: only `T-IGX-043-M`).

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`); never `-p no:cacheprovider`. Step 1 is literal (Git Bash): the lock is removed also on failure; acquire exit `2` means nothing ran and is not a test result. No command was run while planning.

1. `python D:/Projekty/_wt/_locks/_acquire.py && (trap 'rm -f D:/Projekty/_wt/_locks/pytest.lock' EXIT; uv run pytest tests/unit/architecture/test_seam_ledger_gate.py tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py tests/unit/architecture/test_fc1_router_and_loop_construction_gate.py tests/unit/architecture/test_rw_bnd05_runtime_context_construction.py tests/unit/architecture/test_rw_exe02_agent_runtime_context_construction.py)`
2. `uv run python scripts/maintenance/check_seam_ledger.py`
3. `uv run python -m scripts.governance.igx_gov ticket`

Red-first does not apply: no code or test is written.

## 6. Operator questions

| ID | Question | Recommended default (assumed here) |
|---|---|---|
| Q1 | Where are S4a, S7a, S9, S11 (and the S10 detail) defined? | the owner publishes them as tracked text; no gate is built without it |
| Q2 | Is the `T-IGX-046-F` PT-G01 scaffold superseded by this ticket? | yes; that file is not edited |
| Q3 | What to do about the DAG ordering gap? | record only |
| Q4 | Implement the gates by amendment of this plan or by new tickets? | amendment (new digest), merged before G2 |

## 7. Risks and escalation triggers

- Risks: definitions never arrive and the gates miss G2; existing tests may be red.
- Escalate: missing definitions or access; any proposal that changes the meaning of an existing gate (not delegated); any need to edit outside section 3.

## 8. Review and out of scope

Independent V reviewer who did not write the diagnosis; checks each row against its cited source. Out of scope: gate code, tests, ledger YAML, CI, product paths, `T-IGX-046-H`, `T-IGX-046-G`.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-I.md` and no AI-tool attribution.
