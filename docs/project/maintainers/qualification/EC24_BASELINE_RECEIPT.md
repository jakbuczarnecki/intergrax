# EC-24 / W0 baseline receipt (mandate M-003)

Revision: `development` `c8bfaa9a4fae0af0661534067fab2f0e4bcee5b5` (includes PR #1305). Recorded 2026-12-08. This supersedes the EC-24 section of `EC01_EC20_EC24_EVIDENCE_RECEIPT.md`. This receipt is not an independent audit and certifies nothing.

## Findings and registers

| Check | Result |
|---|---|
| Campaign A `FINDINGS.jsonl` | 240 unique ids (239 `OPEN`, 1 `MERGED`) |
| Master finding matrix and campaign requirement trace | 240 ids each; none missing, none extra |
| Debt register `register.jsonl` | 1073 unique ids; 38 linked `EQOA-*` ids, all known |
| `scripts/governance/check_enterprise_debt_register.py` | OK |
| `scripts/governance/validate_policy_registry.py` | OK |
| `python -m scripts.qualification.ec_requirement_completeness` | exit 1: 171 finding gaps (the EC-18 count), no gap in work items or criteria |

The sets agree. Dispositions are not settled: matrix `NOT_STARTED` 107, `BLOCKED` 77, `PLANNED` 52, `MERGED_TO_TRAIN` 2, `MERGED` 1, `PARTIALLY_VERIFIED` 1. No register or matrix row is changed here. The matrix row `EQOA-A4-007` and `EDER-N-0003` still read open; their owner can settle them from the section below.

## governance-fast (`tests/unit/governance/`)

| Run | Result |
|---|---|
| CI job 147766712416 (Linux, `-n auto`) | 3311 passed, 2 failed, 2 skipped, 1 collection error |
| Local (Windows, no xdist, three processes) | 3296 passed, 1 failed, 3 skipped, 16 errors |

| Cause | Tests | Where | State |
|---|---|---|---|
| Stale test pin: `governance/TRUSTED_POLICY_PIN.yaml` changed after the pin in `test_claude_surface_unchanged.py` (latest change `5c87e1ccc`) | 1 failed | CI and local | open; governance path |
| Certification debt: EVOL-X entry PCD-02 (A-11: audit publication not a strict ancestor, audited scope changed) in `test_evol_x_real_repo_fresh_clone.py` | 1 failed | CI | open; needs the EVOL-X audit publication |
| Test source defect: repeated `contract_schema` argument in `test_sdd_delivery.py` | 1 collection error | CI and local | fix in PR #1302 (open) |
| Local environment: Windows "Filename too long" while the fixture clones the repository | 15 errors | local only | the same file runs on CI; not rerun locally with long paths (the guard denies git config through the environment) |

No governance-fast failure is a product runtime defect.

## A4-007

One call site was still open: `materialize_roster_certifications_for_agents` (also reached through `apply_roster_agent_governance`) imported a serialized `import_path` with no allowlist. It now imports fail-closed against the registered product packages.

Negative tests: `test_a4007_certification_import_refusal.py`, `test_a4007_load_agent_class_refusal.py`, `test_a4007_caller_import_refusal.py`, `test_a4007_migration_gate_allowlist.py`. With `test_a4007_import_policy_derivation.py`, `test_g01_import_loader_prefix_check.py` and `test_agent_certification_gate.py`: 44 passed.
