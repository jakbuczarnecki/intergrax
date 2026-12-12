# ARCH-FREEZE EDER residual qualification records R01-R03 (AFS-W2-03)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-03).

These records state what each EDER delivery node (`WP12_DAG.md`) delivered and what still lacks qualification. None of them records a PASS, and none changes an FRZ status. Observed on `e4f72c4eccdb0c1f18ad3d11056be9adf5182d48` plus the register changes of this work item. Numbers marked "register" are computed from `enterprise_debt_register/register.jsonl`.

## R01 - register data load, reconciliation, exclusions, owner vocabulary (PT-R01)

- Delivered: `register.jsonl`, `reconciliation.json` (`rows_total` 1073, generated at `3bf6b00ba13c457662581652f830411cb93cd5c6`), `exclusions.jsonl` (155 lines), `owner_vocabulary.proposed.json`. Plan: `governance/tickets/plans/PLAN_T-IGX-047-A.md`; the node ledger records it as landed (`c9ca2b406`).
- Check run here: `check_enterprise_debt_register.py` exit 0.
- Residual: no record of the reproducibility review named for this node was located in the repository. The generator script is kept outside the repository (plan, sha256 only), so the load cannot be re-run from tracked files.

## R02 - register integrity check, tests, CI step (PT-R02)

- Delivered: `scripts/governance/check_enterprise_debt_register.py`, `tests/unit/governance/test_check_enterprise_debt_register.py`, `tests/unit/governance/test_pt_r02_eder_workflow.py`, `.github/workflows/enterprise-debt-register.yml` (`0eec5efde`, `889bd4d0b`; ticket T-IGX-115-K).
- Check run here: the script, exit 0. The two test files were not re-run in this work item.
- Residual: the independent audit `PT-AUD-ENF1` is outstanding (no record located). The node ledger records that the workflow is not a required check; GitHub settings were not read here.

## R03 - owner confirmation, severity, impact per wave (PT-R03, continuous)

- Delivered: owner vocabulary confirmed (DP-47 option a, `cb60f683f`); register: `owner_status` CONFIRMED on 1073 of 1073 rows.
- Residual (register): severity UNRATED 37 rows; FRZ impact UNKNOWN 489 rows; `accountable_person` set on 0 rows; lifecycle INGESTED 877, TRIAGED 192, CLOSED 4.
- UNKNOWN-impact rows may not be deferred or accepted (register README section 6), so this residual blocks those routes for the affected rows.

## Freeze counters

`uv run python scripts/qualification/eder_freeze_counters.py`; values and Operator choices: `ARCH_FREEZE_EDER_FREEZE_PREP.md`.
