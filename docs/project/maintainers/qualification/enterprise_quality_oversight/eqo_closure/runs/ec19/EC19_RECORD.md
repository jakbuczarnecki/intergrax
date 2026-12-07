# EC-19 / R19 — integrity and ownership of the strict GCA result

Ticket: `governance/tickets/T-IGX-307-A.md`. Date: 2026-12-07.
Tested revision: `178c06b6f` (`development` `fa54a2345` plus one test-fixture commit; no product file differs). The fixture change here is identical; `178c06b6f` stays on branch `igx/t-igx-298-a-ec19-strict-gca`.

**Verdict: PARTIAL — EC-19 is not closed.** The lifecycle results hold; the blockers are listed below.

## Results

Command (Windows, `uv run --frozen --no-sync pytest -q`) over:

- `tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py`
- `tests/unit/runtime/observability/test_otlp_exporter.py`
- `tests/unit/runtime/observability/test_otlp_http_transport.py`
- `tests/unit/runtime/observability/test_w5_h1_otlp_dependency_contract.py`
- `tests/unit/runtime/integrations/test_otlp_observability_integration.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`
- `tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py`
- `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py`
- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`

Result: **85 passed, 1 warning**. Before the fixture repair the same set gave 82 passed and 3 errors
(`strict post-run governance requires trace_db_path` in the host smoke).

The `pytest` process does **not exit** after the summary (blocker B1).

## Owner bindings

IDs from `enterprise_debt_register/owner_vocabulary.proposed.json` (confirmed by DP-47 option a; no person is assigned).

| Area | Accountable owner |
|---|---|
| Observability | `DOMAIN:OBSERVABILITY` |
| Compatibility / replay | `COMPAT-X` (accountable); `ROADMAP-REPLAY-X` supplies replay evidence |
| W4 (`EQO-W4-01..05`) | `OPERATOR` (the requirement trace names the EC-09 / B2 owner) |
| Evidence debt | `QUAL-X` |
| Strict GCA | `PROD-Q` |

## R19 elements on the tested revision

| Element | State |
|---|---|
| Result at an identifiable revision | Met: `178c06b6f`. |
| Qualified code and evidence on `development` | Met only after this change merges. |
| Evidence revisions are ancestors | `893ad988b`, `33214c615`, `73591e5d2` are ancestors of `fa54a2345`. |
| Required gates pass | **Not met**, see B1 and B2. |
| No unaccounted product change | Not assessed here; this change alters no product file. |
| No gate bypass | No bypass used for this change; no repository-wide claim. |
| Independent qualification evidence | **Missing**, see B3. |

## Blockers

- **B1 — startup failure keeps the process alive.** After
  `test_launcher_owned_lifespan_attachment_failure_releases_writer_lease` one non-daemon
  `dependency-admission-boundary` thread remains, on a revision that contains the `T-IGX-262-A` fix (#1115).
  Path: `create_governed_contractor_strict_production_asgi_app` → `build_harness_host_runtime` →
  `build_declarative_invoker_for_application_host` → `materialize_tool_dependency_attempt_boundary`;
  when attaching the lifespan fails afterwards, nothing closes the boundary.
- **B2 — red qualification gates** (observed on `development` `a67571047` by the EC probes):
  `harness_01` (2 unclassified-reference gates), `prod_q` package B `test_pb_s13`,
  `roadmap_replay_x` (3 mechanical exit gates), `pdc_x` `test_xd_12`.
- **B3 — independent evidence.** The implementing session cannot supply it.
