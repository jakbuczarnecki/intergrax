# K1-D lane plan: storage / integrations / MCP / plugins

Status: PLAN (planning only). Baseline: local `development` `aabd3925c`. No code or tests were run.
Intended path was `agent-env/plans/af-close/K1-D.md`; plan mode allowed only this file.

## Context

AF-CLOSE lane K1-D closes the storage, integration, MCP and plugin rows before G2.
Implementation starts only after SCOPE (GA.3) and `GO K1-D <batch>`.
New tickets use T-IGX-079+ (number assigned at GO; 078-A is taken; check origin first).

## Findings (several brief or WORKLIST premises are stale)

| Item | Finding |
|---|---|
| gate-tests collection | At HEAD `gate-tests` already runs `uv sync --extra dev-ci --extra dev-unit-cert --frozen` (`unit-tests.yml:286`). `dev-unit-cert` holds `fastmcp>=3.3.1,<4` and `langchain-core` (`pyproject.toml:332-346`). **Decision: no new extra, no lazy import, no `pyproject.toml` / `uv.lock` / workflow change.** The failure reproduces only in a `dev-ci`-only environment. `run_regression_gate_ci.py --profile all` syncs `dev-ci` and then runs the full gate (read from code, not run): route to K3 as optional. |
| langchain modules | Seven modules import LangChain unguarded; only `tests/unit/tools/providers/rag/test_rag_scope.py` carries the `gate` marker. "Two modules" is not confirmed. |
| KR-16 "pymongo" | KR-16 is the stale RAG loader tests (K1-F, WL-K1-F-08). The pymongo item is **KR-17** (K1-B B2). Neither is in a K1-D write set. |
| KR-07 | Confirmed by reading: `open_mongodb_document_store` returns `MongoDBDocumentStoreIntegration`, which has neither the `DocumentStore` nor the conditional methods. The inner adapter and client have the conditional ones. `scripts/ci/durable_diagnostics_external_proof.py` does not exist; the caller is `harden_1c_restart_proof_worker.py:131-161`. |
| KR-27 / MCP P8 | `register.py` registers `ollama` for `EMBEDDING_PROVIDER`. Fix `c3d5b7005` and the MCP P8 merge `98dfba9ba` are both ancestors of HEAD, so the "after P8" gate is met. One order-dependent failure stays recorded (`PDC_DEBT_REGISTER.md:204`). |
| KR-24 | The scaffold already defaults MCP to `false`. The strict xfail says STRICT agent-contract authority resolution fails during package emission. The failing call is unverified. |
| vector `inmemory` | BETA in the manifest is correct. Package A made strict composition refuse non-STABLE stores. Two nodes are the likely reds (inference from `.tmp/session/af-g/gate-unit-4.log`, run SHA unverified): `test_orchestration_execution_reaches_internal_nexus_backend`, `test_fresh_runtime_store_cannot_resolve_seeded_projection`. |
| APP-TOOL cluster | 22 nodes fail in the same unpinned log: missing policy fragment `harness.policy_smoke`, missing STRICT embedding binding, unavailable guardrail vendor engines, type and validation errors. |

## Batches (one ticket draft each)

### B1: Mongo conditional document store (KR-07, WL-K1-D-01)
- Ticket: T-IGX-<N>-A. Depends on: K1-B B2 merged.
- Write: `intergrax/integrations/providers/document_store/mongodb/integration.py`, `tests/unit/integrations/providers/document_store/test_mongodb.py`. `client.py` needs no edit (narrower than WORKLIST).
- Design: the wrapper delegates `get/put/delete/query/close` and `put_if_absent/replace_if_match/delete_if_match` to `_require_store()`, so the catalog result satisfies `ConditionalDocumentStore` (`contracts/document_store.py:394-459`). An inner store without conditional writes raises `IntegrationConfigurationError` (check in `from_client` if every caller allows it; never emulate with get+put). Keep the factory return type, because LKW proof scripts check `isinstance(..., MongoDBDocumentStoreIntegration)` and `memory_wiring.py:353` uses `as_document_store()`. First step: check whether any consumer also expects the partition atomic batch methods on the wrapper.
- Red-first: `test_mongodb_store_implements_conditional_document_store`, plus a new negative test for a non-conditional inner store.
- Test: `uv run --frozen pytest tests/unit/integrations/providers/document_store/test_mongodb.py -q --tb=short`
- Acceptance: file green, no skip/xfail, import boundaries kept. The live proof (`durable-diagnostics-external-proof`, manual, real Mongo) is recorded in the K2 CI run, not claimed here.
- FRZ: none cited (KR-07).

### B2: Verification pack, no product write (KR-27, KR-23; WL-K1-D-04, -02)
- Ticket: none while read-only; evidence under `.tmp/proof/af-k1d-verify/<run>/`.
- Run separately, under the shared pytest lock:
  - `uv run --frozen pytest tests/unit/integrations/test_p2_002_b2_embedding_provider_catalog.py tests/unit/integrations/test_p2_003_explicit_contract_specs.py tests/unit/applications/test_harness_evaluation_wiring.py -q --tb=short`
  - `uv run --frozen pytest tests/unit/applications/test_mcp_surface_opt_in.py tests/unit/applications/test_mcp_surface_opt_in_runtime.py tests/unit/applications/test_mcp_catalog_e2e_hung_server_qualification.py -q --tb=short` (with `dev-ci` + `dev-unit-cert`)
- KR-23: classify each red as environment, test defect or product defect (stub LLM and long start timeout per NT-KR-23-01).
- Acceptance: KR-27 green gives K4 a close proposal; KR-23 gets a per-node class. A test-only fix becomes T-IGX-<N>-B (write set: those three MCP files). A product defect is `ESCALATION` with named files.

### B3: Product scaffold MCP opt-in (KR-24, WL-K1-D-03)
- Ticket: existing T-IGX-039-A (draft; needs plan, digest and approval). Depends on: B2 (shares `test_mcp_surface_opt_in.py`).
- Write: `intergrax/scaffold/**` (narrow after diagnosis; likely `new_application_product.py` and its templates), `tests/unit/applications/test_mcp_surface_opt_in.py`.
- Step 1: capture the real exception behind the xfail with a throwaway harness under `.tmp/`, then name the files in the ticket plan. If the fix is outside `intergrax/scaffold/**`, escalate.
- Test: `uv run --frozen pytest tests/unit/applications/test_mcp_surface_opt_in.py -q --tb=short`
- Acceptance: `[product]` passes with the xfail removed; `INCLUDE_MCP=false` stays; STRICT authority is not weakened.
- FRZ: none cited (KR-24, R-P7-02 scaffold part).

### B4: Strict vector store tests (WL-K1-D-05)
- Ticket: T-IGX-<N>-C, test-only. Depends on: K1-F gate re-run (WL-K1-F-13) to confirm the node list.
- Write: `tests/unit/applications/architecture/test_npsc1_harness_host_execution_surface.py`, `tests/unit/applications/test_production_composition_store_continuity.py`.
- Design: bind a STABLE store (Qdrant) with `resolve` patched, as in `test_af_a_strict_vector_store_composition.py:68-95`. Do not promote `inmemory` and do not change `_assert_strict_vector_store_catalog_admission`.
- Stop condition: if a product strict profile in `intergrax/` or `applications/` binds `inmemory` itself, that is a product defect: escalate.
- Test: one pytest command over the two files plus `tests/unit/rag/vectorstore/test_af_a_strict_vector_store_composition.py`.
- Acceptance: green, refusal tests unchanged. FRZ: none cited (package A intent).

### B5: APP-TOOL cluster triage (WL-K1-D-06)
- Ticket: T-IGX-<N>-D. Depends on: K1-F gate re-run (K0.1 is merged).
- Read/write: the four `tests/unit/applications/{test_application_owned_tool_conformance,test_capability_alias_middleware,test_integration_tool_profile,test_tool_skill_bootstrap_evidence}.py` and `tests/unit/integrations/providers/llm_guardrail/{test_chained_backend,test_nemo_guardrails}.py`.
- Step 1: one pytest command over the six files at the current SHA; classify per node.
- Rules: stale fixtures are fixed in tests. No vendor engine installs or new integrations, no skip/xfail; guardrail tests use injected fakes only where that keeps what they assert. A product defect splits into its own ticket after escalation.
- Acceptance: every node green or escalated with named product files; the expected-red set only shrinks.

### B6: Qualification replays (WL-K1-E-03, -04; execution lane K1-D)
- Tickets: existing T-IGX-043-C and 043-D (`plan_approved`). No tracked write; evidence under `.tmp/proof/`. Depends on: GA.3; confirm with K1-E that they are not run twice.
- Tests: exactly the test contracts in those tickets, one command at a time (red-first at baseline, green at the fix, listed regression, ruff/pyright for 043-D). The 043-C census (A-05) stays unauthorised.
- Acceptance: logs with exact SHA, handed to the independent audit; no PASS recorded by the implementer.
- FRZ: FRZ-SEC-04, FRZ-CFG-02/06 (043-C; confirm the matrix state after GA.2), FRZ-PRD-07 (043-D).

## No K1-D batch

- gate-tests item: closed as no-change (see Findings). Optional tests-only hardening: `test_unit_certification_environment_contract.py` searches the whole workflow file, so another job can satisfy it; scope the assertion to the `gate-tests` block (can ride with B2's follow-up ticket as a named file).
- FRZ-PLG rows (all OPEN, close only through T-B7-PROMOTE-PLG audit):

| Row | Owner |
|---|---|
| PLG-01, 02, 06, 07 | K1-E (043-J; WL-K1-E-10), evidence in K3 PT-G02; PLG-01 docs PT-D07 |
| PLG-03, 04 | K3-08 evidence; no RW product owner found (A4-016, A4-020) |
| PLG-05 | K1-C B3 (EX-D6-03, 051-B) and K1-E (043-A, WL-K1-E-01) |
| PLG-08 | K4: DP-30 exception record (Q-RW-19), not a product row |

PLG-08 record for K4 (Q-RW-19): UPGRADE stays raised until built; exception with a reopen condition in the freeze documents (T-AF2-MANIFESTS, PT-D06); UPGRADE is neither PASS nor N/A; NT-ROW-160 is not UPGRADE evidence. **Conflict to resolve first:** `agent_distribution/admin_service.py:963` implements a governed `upgrade_agent` (and `skills/host_lifecycle.py:184` an `upgrade_skill`), while Q-RW-19 says UPGRADE is ABSENT. Production composition of these paths is unverified.

## Order

B2 (read-only, can run first) → B3. B1 as soon as K1-B B2 merges. B4 and B5 after the K1-F gate re-run. B6 after GA.3.
Writer slots (max 2): B1 and B4 are disjoint and may pair; B3 and B5 are serial against anything touching their files. Never two test processes at once.

## Write-set overlap

| Lane | Overlap | Handling |
|---|---|---|
| K1-A | none found | - |
| K1-B | B2 writes `mongodb/client.py`, `mongodb/opens.py`, `test_mongodb.py` | B1 after K1-B B2; shares only `test_mongodb.py` |
| K1-C | B5 writes `scaffold/new_application_product.py` | B3 merges before K1-C B5 (which runs last), or rebases; never in parallel |
| K1-C | B2 dispositions `langchain_ollama` in `rag/embedding/...`; K3 adds `ollama` to ban lists | K1-D writes no Ollama product file |
| K1-E | E-03/E-04 shared execution | one runner, agreed at GO |
| K1-E, K1-F, K3 plans | not yet written | re-check at GO |

## Risks

- Any `intergrax/` change (B1, B3) invalidates IIAC activation (ACT-N11) and moves EBH-7 pins; both are re-done only after G2. Do not rebind in this lane.
- `intergrax/`, `scripts/`, `.github/`, `pyproject.toml` and `uv.lock` freeze at G2, so B1, B3 and any escalated product fix must land before it.
- B1: `isinstance` on a runtime protocol checks method presence only, hence the fail-closed inner-store rule and negative test.
- B3 and B5 sizes are unknown until diagnosis.
- Failure evidence for B4 and B5 comes from an unpinned log; reconfirm before editing.
- K4 corrections: WORKLIST/master "KR-16 pymongo", KR-07 `file_scope`, K1-D-04 P8 gate, BOARD gate-tests follow-up.

## Verification

Per batch: its single pytest command, `ruff check` on changed files, `uv run python -m scripts.governance.igx_gov ticket` for product-path commits with the `Ref:` trailer, then independent REVIEW_PASS before the local merge. No push, PR or merge to origin.

## Critical files

`intergrax/integrations/providers/document_store/mongodb/{integration,opens,bundle}.py`, `intergrax/integrations/contracts/document_store.py`, `intergrax/scaffold/new_application_product.py`, `intergrax/rag/vectorstore/bootstrap/integration_vectorstore.py`, `.github/workflows/unit-tests.yml`, `pyproject.toml`, `known_red_register.v1.json`.
