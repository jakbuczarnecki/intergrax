# PT-Q02 delta re-audit, AFS-W4-01 (35fbfa7ff..bcb445293)

Auditor: independent igx-reviewer (non-implementing, read-only), 2026-12-16.
Verdict: PASS-WITH-F5-PENDING (becomes PASS when the re-pin PR closes F5 and N3).

| Finding | Status | Evidence |
|---|---|---|
| F1 BLOCKING | CLOSED | Both diff helpers now go through `changed_paths_strict` (`--no-renames`, `-z`, `quotePath=false`, raises on git failure): `scripts/governance/iiac_common.py:118-157`. Caller still fails closed (`verify_iiac_role_separation.py:175`). Negative tests for rename to `docs/`, non-ASCII path and git failure: `tests/unit/governance/test_iiac_negative_guards.py:323,329,339`. IIAC Session B PASS on d3423efbb, separate auditor and certifier. Activation rebound in `IIAC_POLICY_ACTIVATION_RECORD.json` (IIAC-OD-AFS-W4-01-R1-F1-DIFF-HELPERS). |
| N1 BLOCKING | CLOSED | `tests/unit/governance/test_iiac_new_verifiers.py:254` expects `DELEGATION_OUTSIDE_APPROVAL_HISTORY`, rules out `DELEGATION_NOT_ANCESTOR`, has a control run without `--approval-commit`. Mutation 06 (`elif False:` at `verify_iiac_delegation_refs.py:288`) killed (`test_matrix.txt` (d)). |
| F5 MAJOR | OPEN, closed by the re-pin PR | No ARCH-FREEZE audit register in the delta. |
| N3 MAJOR (new) | OPEN, closed by the re-pin PR | G2 and EBH-7 pins name 8736cf312 (M0); bcb445293 (#2123) changes a test after M0, and at M0 the ACT-N08 tamper test fails, so M0 is not a green G2. Re-pin to bcb445293. `tests/` is not held, so the held-path guard is unaffected. |
| N2, F8 INFO | unchanged | not touched by the delta |
| F2-F4, F6, F7 | stand | not reopened |

No weakened test or gate: the R2 tamper test is stronger; `test_pfp` replaced the "inactive" assertion with structural, ancestry and ladder-equality checks after G2-02 activation; ebh_7 pins are compared with the separately kept SHA ladder; `conftest.py` and `pytest_environment_preflight.py` stop the run with exit 4 on an environment problem and skip nothing.

Candidate deferred findings (non-blocking):
- DF-a: `held_path_freeze.v1.json` history lists `OD-AF-W4-01-R1-G2-REPIN` twice; the T and M0 re-pins cannot be told apart.
- DF-b: `AFS_G2_01_CANDIDATE_GATES_RECORD.md:70` says "re-pinned to T" (contradicts M0); `B6_EVIDENCE_CONSISTENCY_MATRIX.md` and `L3_REPLAY_RECORD.md` label the current pin "AFS-W3-22-P3 re-pin".
- DF-c: IIAC Session B auditor and certifier IDs are designation strings, not host session UUIDs; assurance is process-enforced only.

Limits: the auditor ran nothing; digests, pass counts and mutation results are taken from the producer's evidence.
