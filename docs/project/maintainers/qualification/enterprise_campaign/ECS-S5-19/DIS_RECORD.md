# ECS-S5-19 (WB05) - DIS record (producer dispositions)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-19, WB05, gap class G-IQ).

Run revision: `8151506f650e3488a08d9a7ffbac46564ed23b4e` (`origin/development` `f66ec6449a1836cddb7ae511358fc432e1653b55`). Preregistration: `PREREGISTRATION.md` sha256 `d40fd1159a8c4dae10c8ec7f854b463ea0281186d8c319862880b1ada1290fcd`, DES commit `40e3ec1fb2ca3f469cc61402a2768ce87b5f4fb7`. Evidence: `EXE_RECORD.md`, `EVD_MANIFEST.json`.

These are producer dispositions. They are not an audit and certify nothing until the independent AUD verdict (bound to the run revision) confirms them. No Operator decision is taken here. No confirmed product defect was found in this run, so no defect is routed to COR.

| Finding | Disposition (producer) | Oracle result | Evidence |
|---|---|---|---|
| EQOA-A2-009 | `ALREADY_CORRECTED_VERIFIED` (candidate, pending AUD) | Test part met; static part met by the oracle's test-only clause | see below |
| EQOA-A4-007 | `ALREADY_CORRECTED_VERIFIED` (candidate, pending AUD) | Met | see below |
| EQOA-A4-020 | `ALREADY_CORRECTED_VERIFIED` (candidate, pending AUD) | Met | see below |
| EQOA-A3-011 | `ALREADY_CORRECTED_VERIFIED` (candidate, pending AUD); the oracle is met, a pinning gate is named but not run | Met | see below |
| EQOA-A7-021 | `NOT_REPRODUCIBLE_AT_REVISION` / `ALREADY_CORRECTED_VERIFIED` (candidate, pending AUD): no Tier-0 import of `agents` or `applications` exists at the run revision | Met | see below |

## EQOA-A2-009

- S-A2009 exited 0 with 85 lines, so the literal "exit 1, empty" form of the oracle is not met. Every line is under a path containing `tests` (`applications/local_workspace_application/tests/**`, `applications/attestation_demo/tests/**`); lines outside a `tests` path: 0 (`run/S-A2009.out`, sha256 in the manifest). The preregistered oracle states that a match in a non-test file is a confirmed defect and that test-file matches are judged separately; none is a non-test match. The original finding counted 8 non-test files (1 in `agents/`, 7 in `applications/`) at the baseline; now 0.
- `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py` 15 passed. By source reading: `_EBH3_R1_SCAN_ROOTS = ("intergrax", "agents", "applications")` (line 22), `_is_tier23_production_module` excludes paths with `tests` and `test_*` files (lines 42-49), `test_ebh_3_tier23_r1_scan_roots_cover_agents_and_applications` (line 162) and a parametrized seeded-violation test over `agents` and `applications` (line 183). So the gate scope that the finding said was `intergrax/` only now covers `agents/` and `applications/`, with a negative test.
- `test_rw_bnd05_provider_switch_gate.py` 8 passed (scan roots include `agents` and `applications`, line 23).
- Judgement of the 85 test-file matches (tests importing the private package): the finding concerned production host factories; test-only use is the case EBH-4 calls test/demo-only. Whether such test imports are acceptable is not decided here; AUD may revise.

## EQOA-A4-007

- Test files named in the oracle all passed (92 passed in the single run): `test_ecs_s0_03_a4007_import_guard` 5, `test_a4007_caller_import_refusal` 13, `test_a4007_certification_import_refusal` 3, `test_a4007_load_agent_class_refusal` 5, `test_a4007_import_policy_derivation` 5, `test_a4007_migration_gate_allowlist` 3, `test_g01_import_loader_prefix_check` 8, `test_agent_certification_gate` 7.
- The ECS-S0-03 record (`docs/project/maintainers/qualification/enterprise_campaign/ECS-S0-03/EVIDENCE.md`) is linked here: the AST scanner fails on a seeded unguarded loader and passes the product, with one pinned exemption (`resolve_agent_contract_from_binding`, `_EXEMPT` at line 29 of the test).
- S-A4007 inventory (7 lines): `agent_resolution.py:62` and `:130` (the second is the pinned exemption), `migration_wiring.py:349`, `wiring.py:84`, `mcp_import_guard.py:76`; `import_allowlist.py:8` is a docstring and `mcp_import_guard.py:74` is the import statement. No site outside the scanner's scope `intergrax/applications/_shared/*.py`; the scanner and its product test pass, so no uncovered call site was found. Limit as in S0-03: sites outside `intergrax/applications/_shared` (`intergrax/agents/readiness/scoreboard.py`, `intergrax/agents/authoring/__init__.py`, which the finding also named) are not covered by this probe and are not claimed.

## EQOA-A4-020

- `test_rw_bnd05_provider_switch_gate.py` 8 passed, 0 failed, 0 errors. The gate keeps a closed list of provider-bundle roots (`CLOSED_PROVIDER_ROOTS`, line 29 onward) over `intergrax/runtime`, `intergrax/applications`, `applications`, `agents` (line 23). Whether the closed list is itself an acceptable owner decision (the finding's recommendation names an owner decision) is not decided here; AUD or the owner can revise.

## EQOA-A3-011

- S-A3011 exit 1, no output: no `hasattr` anywhere under `intergrax/rag` at the run revision (the original finding listed `contracts/vector_store.py:92`, `hybrid/lexical_hybrid.py:64`, `soak/prod_slo.py:328`).
- A pinning negative test exists in the tree: `tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py` (found by file name search, not in the preregistered probe). It was not run here and no result is claimed from it. It is the candidate for AUD or DRV to run.

## EQOA-A7-021

- S-A7021 exit 1, no output: no line in `intergrax/` imports `agents` or `applications` as a top-level package. `test_bnd03_tier0_upward_edges_gate` 7, `test_bnd03b_product_manifest_registry_gate` 2, `test_context_tier0_import_boundary` 1, `test_ebh_5_rpl_g_regression_gates` 5: all passed.
- This matches the original finding's own observation that `product_manifest_registry.py` had only static intra-package imports. The HIGH-claim in the historical row (HIST-F-BND-03B) is not reproduced.

## Blockers and limits

- No exact blocker for any finding in this run. Open items for AUD: the verdict on the test-only `integrations._shared` imports (A2-009); the unrun FRZ-TYP-04 gate (A3-011); the sites outside `_shared` named by A4-007; the closed provider-root list as owner-accepted (A4-020, owner: Integrations owner EBH-2F / ARCH-FREEZE).
- Static greps and gate tests are structural evidence; they are not an adversarial runtime proof that a loader cannot be driven to import Tier-2/3 modules, which the A4-007 finding's recommendation names (the S0-03 behaviour tests and the three refusal tests are the runtime part).
- Earlier receipts (`EC17_W2_CAMPAIGN_B_RECEIPT.md`, EC-18 drafts under `eqo_closure/c/`) reached the same MET states at older revisions; they are not relied on here.
