# PLAN T-IGX-115-K — PT-R02: enterprise debt register check

Status: **FINAL FOR APPROVAL** (batch B3). Not approved. Phase: **pre-G2** (`scripts/` and `.github/` are held from G2).

## 1. Purpose and state

PT-R02 (`WP12_DAG.md`): "EDER batch C: `scripts/governance/check_enterprise_debt_register.py` + tests + CI step". Neither script nor test exists. The register lives in `docs/project/maintainers/qualification/enterprise_debt_register/` (`README.md` marked DRAFT, `register_schema.json`, `register.jsonl`, `reconciliation.json`, `owner_vocabulary.proposed.json`). PT-R01 (`T-IGX-047-A`) excludes the script and CI. The AR-6-03/-04 items cited by the ticket draft were not found in tracked docs (unverified), so the check set below comes from the README and schema.

## 2. FRZ rows, dependencies, phase

- FRZ rows: FRZ-DEBT-01, FRZ-DEBT-05, FRZ-DEBT-06 (RW_PLAN). None is promoted.
- Dependencies: PT-R01 (reported landed in the orchestrator wave plan; ticket status not re-verified); authorization AR-29 (batch B merged). RW_PLAN section 9 was not found to name a PT-R02 edge (unverified).
- Serialization: one `.github/` writer in flight at a time among this ticket, `T-IGX-053-H`, `T-IGX-053-I`, `T-IGX-052-B`, `T-IGX-115-B`. RW_PLAN section 17 puts `T-IGX-052-I` guard prep before PT-S05, PT-S06 and ECAP-EXEC CI parts; it does not name PT-R02 (Q5).
- Downstream: PT-AUD-ENF1.

## 3. Frozen write set

The first four files are **new**.

```text
scripts/governance/check_enterprise_debt_register.py
tests/unit/governance/test_check_enterprise_debt_register.py
.github/workflows/enterprise-debt-register.yml
tests/unit/governance/test_pt_r02_eder_workflow.py
governance/tickets/T-IGX-115-K.md
```

## 4. Technical contract

Script: `check_register_dir(directory: Path) -> list[str]`, sorted findings; standard library and `jsonschema` (already a dependency); read-only, no network, no subprocess; CLI option `--register-dir` defaulting to the tracked directory; exit `0` iff no findings. Checks:

1. every row of `register.jsonl` is a JSON object that validates against `register_schema.json` (including its lifecycle conditions);
2. `reg_id` unique; `origin.id` unique among rows whose `lifecycle_state` is not `SUPERSEDED`;
3. `rows_total` in `reconciliation.json` equals the row count and the sum of `rows_by_basis`;
4. a `CLOSED` row has `reviewed_by` different from `closed_by`;
5. every non-null `owner_ref` is in `owner_refs` of `owner_vocabulary.proposed.json` (entry shape unverified).

Readiness gaps (ingested, unrated or unowned rows allowed by the schema) are not findings. Git evidence pointers are not resolved.

Workflow: name and job id `enterprise-debt-register`; triggers: `pull_request:` verbatim as in `ticket-governance.yml` (which has no branch list), plus `push:` with `branches: [main, development]` (the list in `unit-tests.yml`); no `paths` filter, no job `if`, no `continue-on-error`; `permissions: contents: read`; runner, Python, action pins and `uv sync --extra dev-ci --frozen` as in `ticket-governance.yml`; one step `uv run --frozen python scripts/governance/check_enterprise_debt_register.py`. Not a required check; not an ENT manifest check.

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`); never `-p no:cacheprovider`. Step 1 is literal (Git Bash): the lock is removed also on failure; acquire exit `2` means nothing ran and is not a test result. No command was run while planning.

Red-first commit: both tests and a stub returning `[]`, so seeded mutations of a `tmp_path` register copy (one per check) fail on assertions, not on import. The workflow test starts with `assert path.is_file()` and rejects a path filter, job `if`, removed step and `continue-on-error`.

1. `python D:/Projekty/_wt/_locks/_acquire.py && (trap 'rm -f D:/Projekty/_wt/_locks/pytest.lock' EXIT; uv run pytest tests/unit/governance/test_check_enterprise_debt_register.py tests/unit/governance/test_pt_r02_eder_workflow.py)`
2. `uv run python scripts/governance/check_enterprise_debt_register.py` (expected exit `0`; not verified on current data)
3. `uv run ruff check scripts/governance/check_enterprise_debt_register.py tests/unit/governance/test_check_enterprise_debt_register.py tests/unit/governance/test_pt_r02_eder_workflow.py`
4. `uv run python -m scripts.governance.igx_gov ticket`

## 6. Operator questions

| ID | Question | Recommended default (assumed here) |
|---|---|---|
| Q1 | New workflow file or a step in `ticket-governance.yml`? | new file |
| Q2 | AR-6-03/-04 unavailable: is the check set of section 4 sufficient? | yes; additions need an amendment (new digest) |
| Q3 | Gate a register whose README is still DRAFT? | yes, with no adoption claim |
| Q4 | Committed data fails a check: what then? | no register edit and no allowlist here; separate EDER docs ticket first |
| Q5 | Must `T-IGX-052-I` guard prep merge before this workflow? | yes, same order as other pre-G2 `.github/` writers |
| Q6 | Make it a required check? | no |

## 7. Risks and escalation triggers

- Risks: current data red on first run; merge order with other `.github/` writers delays past G2.
- Escalate: red committed data; schema/field shape differs from section 4; schema and README contradiction; ruleset or settings change needed (forbidden action).

## 8. Review and out of scope

Independent V reviewer who did not implement. Out of scope: register data and schema, README, `check_register.py` kept outside the repository by PT-R01, required checks, ENT manifest, other workflows, product paths.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-K.md` and no AI-tool attribution.
