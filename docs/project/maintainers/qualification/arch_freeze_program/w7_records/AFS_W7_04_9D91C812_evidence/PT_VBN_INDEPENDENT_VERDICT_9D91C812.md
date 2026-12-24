# PT-VBN independent verdict at 9d91c8120c (full text)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-04; Q2; C-AUD).

Audited SHA (M3 candidate, not pinned): `9d91c8120c83b6de36e1d7f164f78e351ee97002`. G2: `ac333eac83a428f0db1f986fe63234cfb826320f`. Previous M3: `026479a835588a281517cf302e390e6770b725bc`. Worktree HEAD used for reading: `a804d6593af265adb1da876f7bfa9343d6b3f91d`; its code, test, script and lock files equal the audited SHA (`delta_reading.txt`, first block, empty).

Paths below that start with `tests/` or `intergrax/` are repository paths. Files named without a path are in this directory.

## 2.1 Vendor/backend dependency inventory: PASS

- `recount.py.txt` run at the tree (`recount.log`): 69 records, 69 unique, `unclassified` 0, validation errors 0; classification 48 qualified / 17 fixed substrate / 4 internal; promised yes 47 / partial 9 / no 13; 25 covered domains and 6 N/A.
- Certifying runs: `vbn_domains.v1.json` names the audited SHA, 31 domains, 25 QUALIFIED, 6 NA_WITH_EVIDENCE, inventory error count 0. `ENT-A-VBN-01` and `VBN-INVENTORY-DRIFT` exit 0 (`ent_audit_vbn_checks.txt`). Both execute the same single test node.
- The earlier gap "48/17/4 split not recounted" is closed by this recount.
- Remaining: none that changes the counts. CONFIG-X historical 54 versus 69 is not claimed equivalent by the dossier and was not re-derived here.

## 2.2 Core hardcoding findings register: PASS

- `prohibited_unresolved`: `VBN-CORE-HARDCODING` and `ENT-A-VBN-02` exit 0 in both certifying runs. The node asserts that `count_prohibited_unresolved()` (`tests/qualification/ebh_6/_findings_register.py:320`) is 0. It reads a register; it does not scan code.
- A4-018: `git grep -nE '^\s*(import ollama|from ollama)'` over `intergrax`, `agents`, `applications` returns four sites, all under `intergrax/llm_adapters/providers/`. Fixed, as OD-AF-26 R3 records.
- PDC-D3-R019: `DEFAULT_MODEL` constants are adapter-owned (R3, N/A). The RAG default embedding provider fails closed: `intergrax/rag/embedding/runtime/resolver.py:83-86` raises `EmbeddingProviderConfigurationError`. The `LLMProfile.lab()` fallback is still in the tree (`intergrax/llm_adapters/contracts/llm_profile.py:108-110`, `intergrax/applications/_shared/llm_routing_wiring.py:108`) and is a recorded limitation by R3 and DF-055.
- Observation: `intergrax/applications/_shared/profile_resolution/field_resolvers.py:276` also assigns `LLMProfile.lab()`, on an explicit "clear" with no upstream value, and records that reason. R3 does not name this site. It is unchanged since the previous M3.
- Remaining: `VBN-SILENT-FALLBACK` executes `tests/qualification/ebh_6/test_ebh_6_config_x_head_reconciliation.py` (4 tests about the CONFIG-X reconciliation). It does not inspect code for silent fallbacks. Neither a gate nor this audit establishes that no unregistered silent fallback exists. The PASS is for the register and its rulings, not for that absence.

## 2.3 Cross-layer replaceability matrix: PASS

- `recount.log`: 56 rows, 48 / 6 / 2, `undocumented_qualified_rows()` empty; the 13 inventory concerns not in the matrix equal the 13 with promise `no`.
- `VBN-REPLACEABILITY-MATRIX` 8 passed, exit 0, both certifying runs.

## 2.4 Fixed substrate registry: PASS (scoped)

- `recount.log`: 5 records, `fixed_substrate_validation_errors()` empty, each `RATIFIED` with scoped qualification evidence.
- R1: single node, single writer. `intergrax/hosting/runner.py:166-179` uses a non-exclusive guard for multi-instance hosting and `FileHostedApplicationInstanceGuard` otherwise. Multi-instance use is outside the claim.
- R2: `intergrax/rag/graph/bootstrap/graph_store_bootstrap.py:25-26` still defaults to `InMemoryGraphStore`; process-local only.
- The 8 promised-extensible concerns classified fixed or internal: all 8 have a behavioral entry that passed. The six `partial` promises are accepted as partial. `application.composition_root` and `prodq.colocated_runtime_adapter_isinstance` are withdrawn by R5; the inventory still reads `yes` because `tests/qualification/ebh_5/_ebh7_terminal_inventory_overlay.py:28-32` gives every non-fixed-substrate row `YES`. The earlier gap is still true in code and is governed by the ruling.

## 2.5 Reachability and production-path proofs: PASS

- `tests/qualification/ebh_5/test_ebh_5_reachability_gates.py`: 6 cases, 0 failures in the `ci pt_v03` JUnit (`nodes.log`), and passed in the local run (`ebh5_reachability.log`).
- `VBN-REACHABILITY` exit 0, 86 passed, both certifying runs. Its entrypoint is `test_ebh_5_behavioral_package_c_v2.py` (behavioral dual-slug proofs), not the reachability gates module.
- Remaining: "reachable" is an over-approximation; the sandbox-provider figure from baseline `7960ae7f6` was not re-measured (those providers are not claimed, OD-AF-18); no live production run.

## 2.6 Behavioral qualification: PASS

- `nodes.log` over the `ci pt_v03` JUnit at the audited SHA: 248 cases, 0 not passed; 56 bindings. The one "not found" line is a binding that joins two nodes with `;` (`integration.relational_store`); both nodes are in the JUnit as passed cases (checked by name).
- `recount.log`: 56 entries, 48 qualified rows, none without an entry, the 8 extras equal the set of 2.4.
- `VBN-OBS-OPS-COUPLING` 1 passed, exit 0.

## 2.7 Current-head rollup: PASS

- Certifying runs ENT-AUDIT `51549501975` and `51549507150`: 91 of 91 checks executed, 0 skipped, 0 non-zero; all 12 VBN checks exit 0 with no findings (`ent_audit_vbn_checks.txt`).
- `promised_unqualified`: 0 records are NOT_YET_QUALIFIED (`recount.log`). `prohibited_unresolved = 0`: see 2.2.
- Local semantic matrix with `ENT_AUDIT_X_SEMANTIC=1` (`ent_vbn_semantic.log`): 12 collected, 11 passed, 1 failed (`VBN-REACHABILITY`), 0 skipped. 12/12 was not reproduced locally.
- Cause of the local red: the worktree environment was synced without the `dev-ci` extras; the second local run (`ebh5_reachability.log`) shows 89 passed and 3 failed, all three `ModuleNotFoundError: No module named 'duckdb'` on the `relational_store` proofs, in the module that `VBN-REACHABILITY` executes. Neither run was repeated.
- Why this is still PASS: the wrapper (`tests/qualification/ent_audit_x/acceptance/_gate_oracle.py`) asserts only executed, not skipped, exit 0 for the manifest check, through the same executor the certifying runs use. Those three properties hold for `VBN-REACHABILITY` at the audited SHA in two certifying runs. This is an inference from the certifying runs, not a local 12/12.
- Remaining: no workflow under `.github/workflows` sets `ENT_AUDIT_X_SEMANTIC`, so CI does not run the wrapper matrix.

### Addendum: local re-run of the four red nodes

With the extra `dev-ci` (duckdb 1.5.6), the `VBN-REACHABILITY` wrapper passed (`addendum_run1.log`, 1 passed, exit 0) and the three `relational_store` nodes passed (`addendum_run2.log`, 3 passed, exit 0). The environment cause is confirmed and the inference above is replaced by a direct result. All 12 wrappers have passed locally, across two invocations, not in one. The first-run red result stays recorded. The 2.7 verdict is unchanged.

## SQLite annex: PASS (scoped by OD-AF-26 R1 and R4)

- `recount.log`: register 54 = discovered 54, symmetric difference empty; 5 adapter / 25 internal / 24 fixed substrate / 0 requiring a decision.
- `VBN-SQLITE-EFFECTIVE` 12 passed, exit 0, both certifying runs.
- One register file changed since the previous M3: `intergrax/runtime/tools/sqlite_idempotency_store.py` (unreadable stored records now raise a typed error, fail closed; the schema version check is unchanged).
- Still true: 28 of the 54 files hold no `schema_version`, `user_version` or `ALTER TABLE` token (list in `recount.log`; a token scan, not a store-by-store review); the older rows were not reviewed store by store, neither by the dossier nor here. V-01 to V-03 are accepted by R4. V-04 stands: `intergrax/utils/sqlite_schema_migration.py` is a lock helper, not a general migration framework.
- Still outside the claim: multi-process and multi-instance use, a per-touchpoint guard, the 14400 s soak.

### L3-R8 cross-process `disk I/O error`

- `ci full` run `51549521490` at the audited SHA failed `test_l3r8_cross_process_terminal_wins_before_revocation` with `OperationalError: disk I/O error` (`ci_runs.txt`; 1 failed, 8106 passed, 3 skipped). The later `ci full` run `51553389970` at the same SHA is green on attempt 2.
- It touches the fixed-substrate file `intergrax/runtime/external_operations/sqlite_tool_life_durable_stores.py` (unchanged since the previous M3) through two processes on one database file. Under R1 that is outside what the annex claims.
- This verdict does not cover cross-process behaviour, the cause of the error, TOOL-LIFE guarantees, or whether the error can occur with a single process. The cause is not established. DF-128 records the class generically as FOLLOW-UP; it does not name this test. Nothing here closes it.

## Result

PT-VBN VERDICT: 7/7 PASS 9d91c8120c83b6de36e1d7f164f78e351ee97002
