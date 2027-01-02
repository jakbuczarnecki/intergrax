# ECS-S2-01-CLX - repair of the known gaps of the COMPAT-X classifier

- Authority: OPD-155 (`OPERATOR_DECISIONS_2026-12-26.md` section 11): "The change of the COMPAT-X classifier is authorised." Limit: "No check is weakened."
- Rows: `S2-F7`, `RP5-5b-7-CLS`, `C-COMPAT-X` of `ECS-S5-42/CURATED_ROWS.json` (not edited here; their owner item records the disposition).
- Base: `e62b9dc87a6571ee65af7864a124b01daabbc927`. Test and record code only; no product file changed.
- This is an implementer record. It is not independently verified and gives no surface verdict.

## 1. Helper outside the identity check (S2-F7)

Before: no executable check existed. The identity of the classifier sources was compared by hand and written in `GATE_VERDICT.md` and the re-pin records; `testing_support/relocated_application_modules.py`, which changes the discovery roots, was in none of those lists.

After: `_compat_x_classifier_identity.py` pins the git blob ids (as `git hash-object` gives them for the path) of the helper and of the classifier modules `ast_signals`, `classifiers`, `clean_registry_state`, `closed_world`, `discovery`, `inventory`, `registry_analysis`, `shim_authority`, `types`. `test_compat_x_classifier_identity.py` fails when a pinned source changes, is missing, or imports a `tests.*` or `testing_support.*` module that is not pinned. A seeded change of each pinned file and the removal of the helper pin are red.

| File | Blob id before | Blob id after |
|---|---|---|
| `_compat_x_closed_world.py` | `2165a102de9a61b9f0084c7ec0157186a0b311d5` | `83d6ced38922d1111649db8cb8c75f33bc4aabcb` |
| `_compat_x_registry_analysis.py` | `00057f8b9002b39013fb7572c88164114d4a671a` | `7e830dd0a114b3ed690e4bda262343996e050cdf` |
| `_compat_x_clean_registry_state.py` (docstring only) | `9e094e5e5418cd2e234ab3fb4fb86c632a19fe58` | `26f9fb031b0ca72a7222330b01a222c47b78a220` |

The blobs of `ast_signals`, `classifiers`, `discovery`, `inventory` and `shim_authority` equal those recorded in `REPIN_4.md` and `GATE_VERDICT.md`.

## 2. Process-global registry state (RP5-5b-7-CLS)

Before: `closed_world`, `registry_analysis` and `_compat_x_event_evolution_inventory` imported `list_registered_payload_schema_ids` from the product registry; only the `conftest.py` of the directory replaced it. Any other consumer of the classifier read whatever had been registered before.

After: the three modules import the defined-state reader (`clean_list_registered_payload_schema_ids`, answered by a fresh child process that imported only the closed-world module, fail closed). The `conftest.py` installation and its checks are unchanged.

Red first, on the base: `test_compat_x_classifier_registry_independence.py` (no `conftest.py` in the child; one extension and one canonical schema registered after import) gave 2 failed, 1 passed (the passing node shows that the pollution is real). The witness of `test_compat_x_registry_state_determinism.py` now produces the unprotected count by putting the live reader back, and additionally asserts that the classifier without the conftest equals the protected one.

Limit: `CONTRACT_SCHEMA_REGISTRY` and `RUNTIME_SCHEMA_REGISTRY` are still read directly. They are literal declarations with no registration function and no writer found in `intergrax/`, `agents/` or `applications/`.

## 3. The six `persisted_without_version` candidates

Rules applied: the two assessments of `_compat_x_persisted_schema_reconciliation.py` (AFS-W3-22-P27): `not_a_persisted_schema` or `durable_unversioned_open_blocker`. That table already assesses the six; the product code was read again at the base. No candidate is relabelled: the detector still emits all six with the same id and kind, and no table row changed.

| Class | Product type | What is written and how it is versioned | Verdict |
|---|---|---|---|
| `PackageAgentContractAuthorityError` | exception class | nothing | not a persisted schema |
| `AgentPackageContractAuthorityService` | service | `PackageAgentContractAuthorityRecord`, field `schema_version` | not a persisted schema |
| `RuntimeRevisionService` | service | `RuntimeRevision`, field `schema_version`; its own `model_dump` calls only compare in memory | not a persisted schema |
| `SQLiteProviderInvocationStore` | store | invocation and outcome payloads with `schema_version` (other versions refused on read), store meta row version 2 | not a persisted schema |
| `DocumentStoreSuspendedExecutionOperationStore` | store | envelope `suspended_operation_backing.v1`, another version refused on read | not a persisted schema |
| `RuntimeEventPublisher` | callback protocol | no field; `RuntimeEvent` and the task checkpoint carry their own `schema_version` | not a persisted schema |

No type among the six is persisted without a version, so no open product finding follows. The live detector count is 26 (these six and twenty of the agent design search and context manager classes, assessed in the same table).

## 4. Closed-world inventory, before and after

Dumped by candidate id and kind: before at the base with the conftest state installed, after without installing it. Raw candidates 7704, surfaces 2164, exclusions 5540, unclassified 0, resolved 7704; counts by kind, every id list and every kind are equal. There is no difference to explain.

## 5. DF-292

Gap 2 does not explain it. The red node `test_ec04_fixture_matches_ec03_exact_accepted_membership` compares a committed fixture with a committed record and reads no registry. Its cause is recorded in `ARCH_FREEZE_DEFERRED_FINDINGS.md`: the `later_membership` of the ECS-S2-01 record lacked six accepted paths (repaired by AFS-W7-05-P429).

## 6. What stays open

- `C-COMPAT-X`: no COMPAT-X surface verdict is given here and no PT-Q node is mapped.
- The classifier change awaits independent review with the final candidate (OPD-154).

## 7. Tests

The whole `tests/qualification/compat_x` package and the two test files that import the COMPAT-X inventory (`tests/unit/contracts/test_mcp_server_definition.py`, `tests/qualification/mcp_server_x/test_mcp_server_x_p7_l1_contract.py`), one pytest process at a time, `scripts/hooks/igx_bounded.py run`, no `-n`.

| Run | Files | Result |
|---|---|---|
| `clx-1` | part 1, limit 2400 s | exit 124, time limit on a loaded machine: no result, not counted |
| `clx-1a` | deprecation and EC-04 files of part 1 | exit 0, 56 passed (2668 s) |
| `clx-1b` | event evolution files of part 1 | exit 0, 107 passed (187 s) |
| `clx-2` | part 2 | exit 1, 157 passed, 12 failed: all in the new identity test, which normalized line endings differently from git for a file committed with CRLF |
| `clx-id` | the identity test after the correction | exit 0 |
| `clx-3` | part 3 | exit 0, 177 passed (2771 s) |

Nodes passed on the final sources: 509 (163, 169 and 177).
