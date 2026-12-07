# T-IGX-350-A | G2 red clusters on development (C-04)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Re-measure and fix by root cause the red clusters of row C-04: `ebh_7`, EBH-5, reference
lifecycle launcher and predictive R4. Clusters that need an Operator or certification
decision stay red and are listed below. No gate, allowlist, skip or xfail changes.

## Fixed (stale tests)

- Predictive R4 showcase: since R4 the engine publishes governed confidence
  (raw x context x analyzer precision x evidence), so a cold-start analyzer is discounted.
  The test still compared the governed value with the raw 0.85 floor. It now keeps the 0.85
  floor on the raw analyzer signal and pins the governed value exactly. The test file also
  drops unused imports.
- `ebh_7` mechanism census (2 tests): T-IGX-218-A added the composition root
  `applications/legal_application/host/retention_wiring.py`, so the closed-world count is 239.

## Left red

- Launcher (6): first error `MemoryTenantScopeError` (the Research host passes no tenant,
  required since T-IGX-051-A Part H). With a tenant passed, strict composition then refuses
  the `inmemory` vector store of `IntegrationProfile.research_product()` (catalog status
  beta). Choosing a stable vector store for that product is a production configuration
  decision.
- EBH-5 (2): four `intergrax/` SQLite modules are missing from the touchpoint annex
  (`agent_design_search/promotion_journal.py`, `sqlite_aggregate_accounting.py`,
  `sqlite_experience_store.py`, `runtime/replay/sqlite_replay_store.py`). Each row needs a
  replaceability classification in an allowlist-like register.
- `ebh_7` certification pins (B5 identity, F10 and the audits derived from it): the tree
  differs from `EBH7_TEST_EXECUTION_SHA`; this needs re-certification, not a test edit.
- Five `ebh_7` relational store tests were environment only: they pass after
  `uv sync --extra dev-ci --frozen`.

## Test contract

- `uv run pytest tests/qualification/ebh_7/test_ebh_7_mechanism_gates.py tests/qualification/ebh_7/test_ebh_7_mechanical_exit_gates.py tests/unit/runtime/prediction/test_predictive_context_intelligence_r4.py tests/unit/runtime/prediction/test_predictive_quality_governance_r4.py`

## Write set

- `governance/tickets/T-IGX-350-A.md`
- `tests/qualification/ebh_7/_constants.py`
- `tests/qualification/ebh_7/_mechanism_registry.py`
- `tests/unit/runtime/prediction/test_predictive_context_intelligence_r4.py`

## Out of scope

- `applications/local_workspace_application/`, `harness_host_runtime.py` (PR #1105).
- EBH-7 certification evidence and pins, COMPAT-X pins.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 3cb0264e04e0f9ebaa28d791a46ad6f25fc3815e
Reviewer session: cli_d31d8d0c-340f-44e9-bd56-09f73d42e51c
