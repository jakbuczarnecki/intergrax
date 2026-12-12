# ECS-S5-19 (WB05) - DES preregistration

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (block "ECS-S5-15 .. ECS-S5-26 Campaign B work areas WB01-WB12", row ECS-S5-19). Closure criteria map: `docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` (WB05 "Architecture boundaries": A2-009, A4-007, A4-020, A3-011, A7-021). Gap class G-IQ. Prerequisite ECS-S0-03 (done): `docs/project/maintainers/qualification/enterprise_campaign/ECS-S0-03/EVIDENCE.md` (A4-007 negative test).

This file is fixed (its sha256 is in `PREREGISTRATION.sha256`) in a commit that precedes the EXE run. The probes and oracles below are not changed after that commit; a deviation is recorded in EXE as a deviation, never edited here.

Run rules: the revision is `origin/development` at run time, recorded in the EXE record; targeted files only; no `-n`; one pytest process at a time. Static probes run from the repository root of the run worktree. `git grep` exits 1 when there is no match; that is the passing exit for the static probes.

## Probes

Probe P-T (single pytest process, one shell, all files; the per-file outcome is read from `-v` output):

```
uv run pytest tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py tests/unit/architecture/test_bnd03b_product_manifest_registry_gate.py tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py tests/unit/architecture/test_g01_import_loader_prefix_check.py tests/unit/context/test_context_tier0_import_boundary.py tests/qualification/ebh_5/test_ebh_5_rpl_g_regression_gates.py tests/unit/applications/test_a4007_caller_import_refusal.py tests/unit/applications/test_a4007_certification_import_refusal.py tests/unit/applications/test_a4007_load_agent_class_refusal.py tests/unit/applications/test_a4007_import_policy_derivation.py tests/unit/applications/test_agent_certification_gate.py tests/unit/scripts/test_a4007_migration_gate_allowlist.py tests/qualification/enterprise_campaign/s0_03/test_ecs_s0_03_a4007_import_guard.py -v --tb=short -p no:cacheprovider
```

Static probes:

```
S-A2009: git grep -n "integrations\._shared" -- agents applications
S-A3011: git grep -n "hasattr" -- intergrax/rag
S-A7021: git grep -nE "^\s*(from|import)\s+(agents|applications)(\.|\s|$)" -- intergrax
S-A4007: git grep -n "import_module" -- intergrax/applications/_shared
```

## Findings: probe and oracle

| Finding | Claim under test | Probe | Oracle (pass condition, fixed now) |
|---|---|---|---|
| EQOA-A2-009 | `agents/` and `applications/` import private `intergrax.integrations._shared.*`; the EBH-3 gate scans only `intergrax/` | S-A2009; in P-T: `test_ebh_3_dependency_ownership_gate.py`, `test_rw_bnd05_provider_switch_gate.py` | S-A2009 exits 1 with empty output, and the two named files have 0 failed and 0 errors. Any matching line in a non-test file is a confirmed defect (recorded with path:line). Matches only in test files are listed and judged separately in DIS. |
| EQOA-A4-007 | config-driven `importlib.import_module` loaders can import a module outside the registered package prefixes | P-T files: `test_ecs_s0_03_a4007_import_guard.py` (AST scanner: seeded violation fails, product passes), `test_a4007_caller_import_refusal.py`, `test_a4007_certification_import_refusal.py`, `test_a4007_load_agent_class_refusal.py`, `test_a4007_import_policy_derivation.py`, `test_a4007_migration_gate_allowlist.py`, `test_g01_import_loader_prefix_check.py`, `test_agent_certification_gate.py`; S-A4007 as call-site inventory | All eight named files have 0 failed and 0 errors and at least one test passed in each. S-A4007 is an inventory, not a pass gate: each listed call site must be covered by the S0-03 scanner result (guarded or the single pinned exemption); an uncovered site is a candidate defect. |
| EQOA-A4-020 | concrete integration providers are selected by enum/string switches in Tier-1/Tier-3 beside `IntegrationProfile` resolution | in P-T: `test_rw_bnd05_provider_switch_gate.py` | The file has 0 failed and 0 errors and at least one test passed. A failure is a confirmed defect candidate; the failing test id is recorded. |
| EQOA-A3-011 | residual `hasattr` capability probing in `intergrax/rag/vectorstore` against FRZ-TYP-04 | S-A3011 | Exit 1 with empty output (no `hasattr` under `intergrax/rag`). Any match is listed with path:line and classified semantic or non-semantic in DIS; a semantic probe is a confirmed defect. |
| EQOA-A7-021 | HIST-F-BND-03B: Tier-0 imports of Tier-3 (`applications/`) or Tier-2 (`agents/`) not reproducible or not excluded | S-A7021; in P-T: `test_bnd03_tier0_upward_edges_gate.py`, `test_bnd03b_product_manifest_registry_gate.py`, `test_context_tier0_import_boundary.py`, `test_ebh_5_rpl_g_regression_gates.py` | S-A7021 exits 1 with empty output, and the four named files have 0 failed and 0 errors. A match of S-A7021 is a candidate defect (a docstring or comment match is recorded as such). |

Global oracle for P-T: exit code 0 and no failed or errored test; a skipped test is recorded with its reason and is not a pass for its finding. A collection error in a named file is a failure of that file's findings.

Out of scope of these probes (limits recorded here, not decided here): dynamic imports outside `intergrax/applications/_shared` (named as non-seams in the ECS-S0-03 record); dispositions are produced from the run, AUD is an independent later step.

## Stage records to follow (this directory)

DES (this file and its hash), EXE (`EXE_RECORD.md`), EVD (`EVD_MANIFEST.json`), DIS (`DIS_RECORD.md`), AUD/COR/DRV/CLS (`PENDING_STAGES.md`, pending the independent audit).
