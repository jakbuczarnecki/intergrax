# KR-19 — import cycle diagnosis (T-IGX-115-F)

Verdict: **CLOSURE CANDIDATE**. Diagnosis only; no file under `tests/` or `intergrax/` changed.

## Base

`1758589d4a5eb0ae93a19ce73d09aa0ea9c776a4` (development `3da2fec104c019ac64356009a0e2681261e20e63` plus the T-IGX-115-C, D and E commits). Local environment extras: `dev-ci`, `dev-ci-rag`, `rag-langchain-loaders`, `parsing-office`, `dev`. 4 of at most 8 pytest runs used.

## Runs

| # | Command | Result |
|---|---------|--------|
| 1 | `uv run pytest tests/unit/test_dep1_dependency_foundation.py -q` | 6 passed |
| 2 | `uv run pytest tests/qualification/pdc_x/p6_repair/test_p6r_observability_import.py -q` | 7 passed |
| 3 | `uv run pytest tests/qualification/pdc_x/p6_repair tests/unit/test_dep1_dependency_foundation.py -q -p no:randomly` (wrapped in `timeout 540`) | 111 passed |
| 4 | `uv run pytest tests/unit/test_dep1_dependency_foundation.py tests/qualification/pdc_x/p6_repair -q` (wrapped in `timeout 540`) | 111 passed |

The KR-19 node `test_default_embedding_bootstrap_imports_provider_only_on_selection` is part of runs 1, 3 and 4. No failure was reproduced.

## The two strict xfail cases

Ids `registry-first` and `registry-first-core-preset` of `tests/qualification/pdc_x/p6_repair/test_p6r_observability_import.py::test_the_statement_succeeds_as_the_first_import_of_a_fresh_interpreter`. Added by `cc1c0efb6`, removed by `97a5187b2` (T-IGX-036-T, item 17), which dropped the redundant module-level `RuntimeEvent` / `JournalRef` imports in `intergrax/runtime/observability/export_boundary.py`. Both commits are ancestors of the base. No `xfail` marker remains in `tests/qualification/pdc_x/p6_repair/` or in the dep1 test file.

## Cycle path (historical, from the removed marker text)

`plugin_register -> runtime.integrations -> observability_otlp -> observability.export_boundary -> runtime.events.store -> sqlite.register -> plugin_register`

The late imports still in `export_boundary.py` (`contracts.agent_run_trace`, `runtime_event_export_mapping`) were not changed and did not fail in any run.

## Limits

Only the orders above were run; the full unit suite order was not. The register `file_scope` naming `runtime/observability_otlp/` is stale; the module is `runtime/observability/export_boundary.py`.

## Requests to the ledger writer

Close KR-19 on this evidence, or correct its `file_scope` if it stays open.
