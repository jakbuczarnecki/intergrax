# AFS-W2-07 expected-red trial record (PT-E02)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (task block AFS-W2-07)

## Result

All 22 gates of the required checks turned red on their seeded defect, each for the seeded reason, and were green on the clean tree.

- Pinned SHA: `65f86e4995f6ae1bad5fb683e01e1226b9efeafd` (clean worktree; base `a84fa5e3692c6c7860213cf24047611b298dc988` plus the two trial commits, which add only the trial driver and its unit test).
- Verdict of the run: `accepted: true`, exit code 0.
- Reproduce: `uv run --frozen python scripts/qualification/afs_w2_07_expected_red_trial.py` on a clean tree. Run time about 11 minutes.
- Run record: `.tmp/proof/afs-w2-07/<sha>/report.json` (not committed) with every command line, exit code and the SHA-256 of every log. The digests below are the first 12 hex characters.

## Scope

- Required checks (section 1.8, `governance/merge_policy/protected_paths.yaml`): `Regression gate / ci-smoke` and `boundary-gates / boundary-gates`.
- Also seeded, because the `main` ruleset requires them and the AFS-W2-11 audit (I-2) left them to this item: `governance-fast` (policy registry validation, governance unit suite) and `governance-policy-pin`.
- The gate list is read from the CI definitions (`smoke_steps`, `boundary-gates.yml`, `unit-tests.yml`). A gate without a seed, a seed without a gate, or an unclassified CI step fails the trial (fail-closed). `tests/unit/qualification/test_afs_w2_07_expected_red_trial.py` covers this, the restore of the tree and the rejection of a seed that changes nothing.
- A red run counts only when its output names the seeded defect (failing test node or the gate's message). Gates that read `git ls-files` see new seeds through `git add --intent-to-add`; the tree is restored and checked clean after every seed.

## Per-gate result

Red = seeded tree, exit code, log digest. Clean = clean tree, exit code, log digest. Each Python file is seeded in a new file or one edit, listed in `report.json` (`seeded_paths`).

| Gate | Seeded defect | Red | Clean |
|---|---|---|---|
| ci-smoke / check_environment_conformance | `pyproject.toml` version changed (lock drift) | 1, 22271345e52d | 0, 896f8aba3b10 |
| ci-smoke / run_ci_smoke_pytest | failing `ci_smoke` test file in `tests/unit/contracts/` | 1, 24f1631d4d9e | CI (below) |
| ci-smoke / check_harness_no_getattr | `getattr` call in `agents/` | 1, 5f7d99c6e46f | 0, 1bbea0dc5662 |
| ci-smoke / check_agents_no_tier3_imports | `import applications` in `agents/` | 1, ebbcf094b969 | 0, 053cead1e90f |
| boundary-gates / check_intergrax_no_applications_imports | `import applications` in `intergrax/` | 1, 40c83faa28e3 | 0, cec0dd4d59bb |
| boundary-gates / check_agents_no_tier3_imports | `intergrax.applications` import in `agents/` | 1, ebbcf094b969 | 0, 053cead1e90f |
| boundary-gates / check_agents_vendor_imports | `import openai` in `agents/` | 1, dd3d57c91646 | 0, 07b6419fa461 |
| boundary-gates / check_agent_registry_bypass | `import intergrax.tools` in `agents/` | 1, a8af8e350615 | 0, 3f038c452ed8 |
| boundary-gates / check_integration_vendor_imports | `import redis` in `intergrax/rag/` | 1, fb87b09b0922 | 0, 0d975602089d |
| PT-G01 test_g01_seam_ledger_closed_world | undeclared cross-seam import in a new package | 1, e6a229ad9fc0 | 0, 0772c9b089b8 |
| PT-G01 test_seam_ledger_gate | ledger rule points at a missing mechanism file | 1, 5d8e6d1db93f | 0, 0772c9b089b8 |
| PT-G01 test_closed_world_tier_gate | forbidden tier import in `intergrax/` | 1, 198d334cfdae | 0, 0772c9b089b8 |
| PT-G01 test_g01_ebh3_scan_roots | private `_shared` import under `testing_support/` | 1, 0ccb6eac3928 | 0, 0772c9b089b8 |
| PT-G01 test_ebh_3_dependency_ownership_gate | private `_shared` import under `intergrax/` | 1, 3be058f0cffd | 0, 0772c9b089b8 |
| PT-G01 test_rw_gates_construction_ownership | unlisted `RuntimeContext(...)` construction | 1, 968fb5affa1b | 0, 0772c9b089b8 |
| PT-G01 test_g01_profile_parity | same new class in the Tier-0 and Tier-3 profile modules, no projection | 1, 65de22e925f7 | 0, 0772c9b089b8 |
| PT-G01 test_g01_direct_serving_count | extra `uvicorn.run` site | 1, 50c2c7957410 | 0, 0772c9b089b8 |
| PT-G01 test_g01_import_loader_prefix_check | unguarded `importlib.import_module(name)` | 1, e8b2c3ef1795 | 0, 0772c9b089b8 |
| PT-G01 test_check_agent_registry_bypass_ast | checker rule for `intergrax.tools` removed | 1, 5e9c413bc5d8 | 0, 0772c9b089b8 |
| governance-fast / validate_policy_registry | registry artifact that does not exist | 1, c8ec78f031b6 | 0, a408c157e5aa |
| governance-fast / unit governance suite | failing test file in `tests/unit/governance/` | 1, e73e2e6c3886 | CI (below) |
| governance-policy-pin / verify_trusted_policy_pin | pinned digest altered | 1, 9f150065330b | 0, 15eb429ab216 |

The PT-G01 rows are run per test file on the red side and as the one CI step (all files) on the clean side; the clean digest is the same run.

## Clean tree of the two broad suites

The CI smoke suite (about 1900 tests) and the governance unit suite (`-n auto`) were not run in full locally (test budget). Their clean result is the CI run on the base commit `a84fa5e36`: Regression gate push run 48829776840 (`ci-smoke`, `governance-fast`, `governance-policy-pin` success) and boundary-gates push run 48829776648 (success). The two trial commits change no file those suites collect other than their own new unit test.

## Findings during the trial

- First run (`86618148b`): two seeds were wrong, not the gates. `import redis` outside `integrations/providers`, `rag` and `agents` is allowed by `check_integration_vendor_imports.py` by design, and an all-zero digest is read by YAML as a number. Both seeds were corrected and the whole trial was rerun at the pinned SHA above.
- Observation, not changed here: `check_integration_vendor_imports.py` bans the `VENDOR_MODULES` only in non-boundary files of `integrations/providers/`, `rag/` and `agents/` under `intergrax/`, so a vendor import in any other `intergrax/` module is not reported. No false green for the scoped rule; the scope is wider than the docstring suggests.

## Not claimed

- The trial does not change CI wiring or the known-red register.
- It covers the gates by one seeded defect each; it is not a mutation test of every rule of a gate.
