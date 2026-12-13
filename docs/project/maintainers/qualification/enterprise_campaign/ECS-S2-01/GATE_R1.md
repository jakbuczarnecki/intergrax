# ECS-S2-01 GATE-R1 - deterministic COMPAT-X gate, extension payload schemas, ledger freshness

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S2-01, contract C-GATE).
Source: findings F1 to F3 of `REPIN_3_INDEPENDENT_VERDICT.md` (branch `ecs-s2-01-rp2-v`). Old records are not rewritten.

## Classifier untouched

The four classifier sources and `_compat_x_closed_world.py` are not edited; no pin, expected count or fingerprint changed. Git blob ids at `origin/development` (`e965e64c9`), identical before and after this change:

| File | Blob |
| --- | --- |
| `_compat_x_closed_world.py` | `2165a102de9a61b9f0084c7ec0157186a0b311d5` |
| `_compat_x_classifiers.py` | `f50480340abe48a21f945bc2d4d34026b28c034c` |
| `_compat_x_inventory.py` | `a6f390f2413d2f2f8cab4ac16d1503de43a5419c` |
| `_compat_x_discovery.py` | `8d3c5e934466098d102ba40bedbab4839896dde3` |
| `_compat_x_registry_analysis.py` | `00057f8b9002b39013fb7572c88164114d4a671a` |

## F1 - defined registry state

Cause: three inventory modules read the process-global payload registry (`list_registered_payload_schema_ids`), which extension modules fill at import time, and the report is `lru_cache`d.

Mechanism (new files `_compat_x_clean_registry_state.py` and `tests/qualification/compat_x/conftest.py`):
- `conftest.py` is loaded by pytest before any test module of the directory, whichever file is run and whatever was collected earlier. It rebinds the registry reader in `_compat_x_closed_world`, `_compat_x_registry_analysis` and `_compat_x_event_evolution_inventory` (the only three readers in the tree) to a function that answers from a fresh child process that imported only the closed-world module. Ids are split into canonical and extension, same contract and order as the original function.
- One child process per test process (cached); the inventory is not built twice.
- Fail closed: child exit, timeout, missing or unparsable output, or an empty state raise `CleanRegistryStateError` with the reason; a reader that no longer exists makes `conftest.py` fail at collection. No filter, no default.
- Why a new test file cannot bypass it: the patch is on the inventory modules, not on the tests, so any file in the directory that builds or reads the inventory gets the defined state; `test_compat_x_registry_state_determinism.py` additionally asserts `uninstalled_targets() == []`. Limit: a new inventory module that imports the registry reader itself (a fourth reader) is not patched until it is added to `PATCH_TARGETS`; a test that calls `list_registered_payload_schema_ids` directly measures the live registry on purpose.
- Limit: an inventory built outside the `compat_x` directory (no such caller exists today) does not load this `conftest.py`.

## F1 - extension schemas

`_compat_x_extension_schema_gate.py` (static AST discovery over `intergrax`, `agents`, `applications`, test directories excluded) and `test_compat_x_extension_schema_gate.py`. Machine-readable output: `python -m tests.qualification.compat_x._compat_x_extension_schema_gate` prints JSON (`report`, `verdict`) and exits 1 when not ok. Sites carry path and enclosing scope, not line numbers.

Dynamic routes, named in `DYNAMIC_ROUTES` (a call that passes a parameter is accepted only there; any other is a problem; a named route that moved is a problem):
- `intergrax/runtime/observability/extension_sdk.py:register_extension_runtime_payload` (the call at line 132; its callers are discovered and resolved to the class they pass, via `PayloadSchemaRegistry.register_runtime_extension`);
- `extension_sdk.py:PayloadSchemaRegistry.register_runtime_extension` (forwarder);
- `intergrax/runtime/events/payload_registry.py:bootstrap_canonical_payload_registry` (canonical bootstrap loop, covered by the inventory).

Pinned registrations (version 1 each, from the base class default):

| Schema id | Registry | Route | Site |
| --- | --- | --- | --- |
| `agents.external_contractor_adapter.milestone_reached.v1` | extension | extension_sdk | `agents/external_contractor_adapter/signals/registry.py:register_signal_schemas` |
| `applications.execution_stage.observed.v1` | extension | direct | `intergrax/runtime/observability/application_execution_stage_signal.py:register_application_execution_stage_domain_signals` |
| `applications.governed_contractor.host_ready.v1` | extension | extension_sdk | `applications/governed_contractor_application/signals/registry.py:register_signal_schemas` |
| `intergrax.decision.lifecycle.signal.v1` | extension | direct | `intergrax/runtime/decision_lifecycle_observability.py:register_decision_lifecycle_domain_signals` |
| `intergrax.decision.verification.signal.v1` | extension | direct | `intergrax/runtime/decision_verification_observability.py:register_decision_verification_domain_signals` |
| `intergrax.token_optimization.signal.v1` | extension | direct | `intergrax/runtime/token_optimization/domain_events.py:register_token_optimization_domain_signal` |
| `security.audit_entry.v1` | extension | direct | `intergrax/runtime/security/security_audit_trail.py:<module>` |
| `platform.security.defense_blocked.v1` | canonical | direct | `intergrax/core/security_bootstrap.py:register_security_payload_schemas` |
| `platform.security.encryption_denied.v1` | canonical | direct | `intergrax/core/security_bootstrap.py:register_security_payload_schemas` |

Five extension schemas register directly (the five of the verdict); two more register through the dynamic route (example agent and application signals). The two canonical late registrations are listed so they are not invisible. Not covered: diagnostic payloads (`_DIAGNOSTIC_REGISTRY`, a different registry), registration through `getattr` or `importlib` indirection (only direct dict access, aliases and the named routes are detected).

## F2 - ledger freshness

`tests/qualification/roadmap_replay_x/_row_head_freshness.py` and `test_roadmap_replay_x_row_head_freshness.py` (new; the existing gate and all rows are unchanged). For each product path with a net diff in `d0f2a205e..HEAD`, at least one row's head must contain the path's latest commit, decided by: (1) ancestry, else (2) identical blob of the path at the row head and at `HEAD` (needed for a squashed PR branch tip, never an ancestor of the squash commit), else red; an absent row-head object is reported, not assumed. Window base is the RP3 delta base: rows accepted under earlier windows are not re-judged (over the older DUP-X window the same check reports 191 stale paths).

Rows that turn red (not edited; ECS-S2-01-RP4 writes them). The test pins the exact set and turns red on any new or repaired entry:
- stale row head: `intergrax/applications/_shared/business_outcome_webhook_verifier.py` (latest `ac91518e1`), `intergrax/queueing/providers/document_store/colocated_worker.py` (`204e16d62`), `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py`, `intergrax/runtime/nexus/nexus_loop.py`, `intergrax/runtime/nexus/uaep/uaep_executor.py` (the last three `4d3accabf`, PR 1734);
- changed paths with no row at all (informational, also pinned): `applications/local_workspace_application/slack_companion/companion.py` and two tests under `applications/local_workspace_application/tests/hosting/` (`204e16d62`, PR 1739), `intergrax/runtime/nexus/agents/agent_engine.py`, `llm_task_classifier.py`, `rules_task_classifier.py`, `task_classifier.py` (`4d3accabf`, PR 1734).
- `intergrax/runtime/events/spine_payload_codec.py` (PR 1730) is not reported by the gate: a P22 row exists and covers it (or it has no net change in the window).

## F3 - corrections to REPIN_3.md

- Its path table omits two #1698 rows: `intergrax/applications/_shared/package_wiring.py` and `intergrax/applications/_shared/roster_agent_contract_authority.py` (rows exist, head `5da1f1462`).
- It states 6 failures for the five-file combination; the independent run reproduces 5 (`7586 == 7585` assertions); this record does not rely on the 6.

## Defect found outside this scope (reported, not repaired)

`test_compat_x_pdc_x_p7_repin_delta.py::test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone` fails at `origin/development` (`e965e64c9`), with and without the defined-state mechanism: the `wire.*` exclusion ids of `intergrax/runtime/nexus/uaep/uaep_executor.py` carry line numbers that moved with PR 1734 (`4d3accabf`). It is not a registry-state effect. Repairing it needs a re-pin of the fixture ids (a pin file, forbidden here); it belongs to the owner of the re-pin (ECS-S2-01-RP4).

## Runs (exit codes)

- New files `test_compat_x_extension_schema_gate.py` and `test_compat_x_registry_state_determinism.py`: 23 passed, exit 0.
- `test_compat_x_inventory_gates.py` in a fresh process: exit 0.
- Same file with `test_rw_supply_strict_validator_refuses_weak.py` (imports `security_audit_trail`) collected first: 40 passed, exit 0.
- `test_roadmap_replay_x_row_head_freshness.py`: 9 passed, exit 0.
- `test_compat_x_pdc_x_p7_repin_delta.py` after the same polluter: 1 failed (the defect above), 29 passed, exit 1; identical without `conftest.py`.
- Not shown: an unprotected run turning red on `7586 != 7585`. The polluter used here did not change the live count of the unprotected run; the pollution is shown in-process by `test_polluted_process_registry_gives_the_clean_event_candidates`. The full compat-x set was not run.
