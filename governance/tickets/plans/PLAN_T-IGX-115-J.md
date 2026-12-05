# PLAN T-IGX-115-J — PT-E03: semantic wrappers and debt gate

Status: **FINAL FOR APPROVAL** (batch B3). Not approved. Phase: **pre-G2** (`scripts/` is held from G2).

## 1. Purpose and state

PT-E03 (`WP12_DAG.md`, T-ENF-3: conftest hook and debt-gate rewrite; findings EQOA-A6-001, A6-006).

- `tests/qualification/ent_audit_x/acceptance/` has no `conftest.py`. Wrappers call `pytest.skip` unless `ENT_AUDIT_X_SEMANTIC` is `1`.
- `scripts/maintenance/check_architecture_debt_register.py` only checks that the register exists and contains `DEBT-`.
- In `docs/project/technical/guides/ARCHITECTURE_DEBT_REGISTER.md` row `P1-ARCH-01` reads **Planned**; the other nine rows of the main table read **Closed**.
- Consumers of the gate: `scripts/gates/check_ideal_harness_l3_gates.py`, `scripts/ci/script_paths.py` and the two `ideal_harness` tests in section 5 step 1. A strict gate turns them red while `P1-ARCH-01` is Planned (inferred from the code, not run).

## 2. FRZ rows, dependencies, phase

- FRZ rows: FRZ-DEBT-01 (RW_PLAN lists PT-E03) and the REG family (node ledger); no single FRZ-REG row was found naming PT-E03. None is promoted.
- Dependencies: PT-D02 (reported landed in the orchestrator wave plan, unverified here), EDER schema AR-22; authorization AR-32; DP-66. RW_PLAN section 9 was not found to name a PT-E03 edge (unverified).
- Downstream: PT-AUD-ENF1; PT-WD (`T-IGX-043-I`, which needs PT-E03 merged; some W-D tests may already exist: ordering gap, unverified).
- Merge precondition: Q1 resolved, so the consumer tests in step 1 and the script in step 2 of section 5 are green.

## 3. Frozen write set

The conftest and both tests are **new**.

```text
tests/qualification/ent_audit_x/acceptance/conftest.py
scripts/maintenance/check_architecture_debt_register.py
tests/qualification/ent_audit_x/acceptance/test_e03_debt_gate_content.py
tests/qualification/ent_audit_x/acceptance/test_e03_semantic_wrappers_fail_not_skip.py
governance/tickets/T-IGX-115-J.md
```

## 4. Technical contract

- Hook: when `ENT_AUDIT_X_CERTIFYING` equals `1`, every skipped item or skipped module under `acceptance/` is reported as failed with the skip reason. Otherwise behaviour is unchanged. `xfail` outcomes are unchanged. Wrapper files are not edited.
- Gate: `check_register(path: Path) -> list[str]`, sorted findings. It reads only the table headed `ID | Layer | Description | Owner | Target wave | AUDIT-IDEAL ID | Status` (the annex table is ignored). Findings: missing file; header not found; no rows; a row without seven cells; a Status not starting with `**Closed**`.
- CLI unchanged in invocation; exit `0` iff no findings. No allowlist, waiver or skip variable. The register is not edited.

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`); never `-p no:cacheprovider`. Step 1 is literal (Git Bash): the lock is removed also on failure; acquire exit `2` means nothing ran and is not a test result. No command was run while planning.

Red-first commit: both tests, `check_register` stubbed to return `[]`, and a conftest without the hook, so cases fail on assertions, not on import or fixture lookup. Gate cases use `tmp_path` registers (good, missing, Planned row, malformed row, no rows, annex ignored). Hook cases drive a temporary tree with `pytester`: call skip, skip mark, module skip, certifying off, `xfail`. The hook test module sets `pytest_plugins = ["pytester"]` and loads the hook by passing the source of `acceptance/conftest.py` to `pytester.makeconftest(...)`; the hook relies on conftest directory scoping, with no hard-coded path.

1. `python D:/Projekty/_wt/_locks/_acquire.py && (trap 'rm -f D:/Projekty/_wt/_locks/pytest.lock' EXIT; uv run pytest -v tests/qualification/ent_audit_x/acceptance/test_e03_debt_gate_content.py tests/qualification/ent_audit_x/acceptance/test_e03_semantic_wrappers_fail_not_skip.py tests/unit/runtime/architecture/test_ideal_harness_l3_depth_gate.py tests/unit/runtime/architecture/test_ideal_harness_l3_w2_depth_gate.py)` (one call; the consumer results, the two `ideal_harness` files, are recorded per test)
2. `uv run python scripts/maintenance/check_architecture_debt_register.py` (exit `0`)
3. `uv run ruff check scripts/maintenance/check_architecture_debt_register.py tests/qualification/ent_audit_x/acceptance/conftest.py tests/qualification/ent_audit_x/acceptance/test_e03_debt_gate_content.py tests/qualification/ent_audit_x/acceptance/test_e03_semantic_wrappers_fail_not_skip.py`
4. `uv run python -m scripts.governance.igx_gov ticket`

## 6. Operator questions

| ID | Question | Recommended default (assumed here) |
|---|---|---|
| Q1 | `P1-ARCH-01` reads Planned: weaken the gate or settle the row? | gate stays strict; the domain owner decides the row under a separate docs ticket merged before this implementation |
| Q2 | Is the DP-66 `.github/` automation of semantic wrappers (and any further DP-66 clause owned by PT-E03) in this ticket? | no; amendment (new digest) before G2; A6-006 stays partly open |
| Q3 | `tests/qualification/ent_audit_x/integration/test_semantic_gate_execution.py` skips on `ENT_AUDIT_X_GATE_MATRIX`: cover it? | no; recorded as residual |
| Q4 | Fail every skip in certifying mode, not only the env-gate skip? | yes |

## 7. Risks and escalation triggers

- Risks: Q1 unresolved keeps the ideal-harness gates red; the number of wrappers that then fail in certifying mode is unknown.
- Escalate: register or product edit needed; consumer outside section 1 turns red; plan/code contradiction.

## 8. Review and out of scope

Independent V reviewer who did not implement. Out of scope: wrapper files, register, `debt_burn_down.py`, consumers, `.github/`, ENT engine and manifest, certifying run.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-J.md` and no AI-tool attribution.
