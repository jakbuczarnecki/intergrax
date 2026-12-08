# EC-19 / R19 — integrity and ownership of the strict GCA result

Ticket: `governance/tickets/T-IGX-307-A.md`. Date: 2026-12-07.
Tested revision: `b286cac6d98f67df2e486f345b1f94de4c724447`, tree `71376eb3bfcaf9eba074f80fec0f671d3c05a3e1`
(branch `igx/t-igx-307-a-ec19-strict-gca`; only a test fixture and this ticket differ from `development`).
It is **not** an ancestor of `development` (blocker B4). Windows, 2026-12-07.

**Verdict: PARTIAL — EC-19 is not closed.** The listed tests passed, but the lifecycle result is
**not established**: the process did not exit by itself (B1) and the revision is not on `development` (B4).

## Results

Command: `uv run --frozen --no-sync python <wrapper> <files>`, where the untracked wrapper calls
`pytest.main(["-q", "-p", "no:randomly", *files])`, lists the non-daemon threads left, then forces exit.
The plain command is `uv run --frozen --no-sync pytest -q -p no:randomly <files>`; it does not exit (B1).
Wrapper source (thread-origin tracing omitted; it only annotates the listing):

```python
import os, sys, threading
import pytest
rc = pytest.main(["-q", "-p", "no:randomly", *sys.argv[1:]])
left = [t for t in threading.enumerate() if t is not threading.current_thread() and not t.daemon]
print("RC", int(rc), "NONDAEMON", len(left), [t.name for t in left])
sys.stdout.flush()
os._exit(int(rc))
```
Files:

- `tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py`
- `tests/unit/runtime/observability/test_otlp_exporter.py`
- `tests/unit/runtime/observability/test_otlp_http_transport.py`
- `tests/unit/runtime/observability/test_w5_h1_otlp_dependency_contract.py`
- `tests/unit/runtime/integrations/test_otlp_observability_integration.py`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`
- `tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py`
- `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py`
- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`

Result: **85 passed, 1 warning**; `pytest.main` returned 0. There is **no natural process exit code**: a plain
`pytest` run of the same files printed its summary and then hung until it was stopped, and the wrapper still found
one non-daemon thread (B1). Before the fixture repair: 82 passed, 3 errors
(`strict post-run governance requires trace_db_path` in the host smoke).

## Owner bindings

IDs from `enterprise_debt_register/owner_vocabulary.proposed.json` (confirmed by DP-47 option a; no person is assigned).

| Area | Accountable owner |
|---|---|
| Observability | `DOMAIN:OBSERVABILITY` |
| Compatibility / replay | `COMPAT-X` (accountable); `ROADMAP-REPLAY-X` supplies replay evidence |
| W4 (`EQO-W4-01..05`) | `EC-09 / B2 owner`, as written in `ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md` (rows `EQO-W4-01..05`); no vocabulary id is assigned there |
| Evidence debt | `QUAL-X` |
| Strict GCA | `PROD-Q` |

## R19 elements on the tested revision

| Element | State |
|---|---|
| Authorized write set | No scope exclusion or unaccounted product change: **not met** for the revision as a whole, see B2 (`test_replay_x_prod_delta_empty_since_dup_x`). `git diff --name-only origin/development...b286cac6d` shows no product file. |
| Required gates pass | **Not met**, see B1 and B2. |
| Result at an identifiable revision | Met: commit and tree above. |
| Results traceable to their revision | Met: commands, revision and outcome are in this record. |
| Qualified code and evidence on `development` | **Not met**, see B4. |
| Evidence bound to the published revision | **Partial**: `git ls-remote origin igx/t-igx-307-a-ec19-strict-gca` contains `b286cac6d`; it is published on a branch only (B4). |
| Evidence revisions are ancestors | The earlier evidence revisions the roadmap ties to EC-01 (`893ad988b`), EC-02/03 (`33214c615`) and EC-04 (`73591e5d2`) are ancestors of `development`; `b286cac6d` is not (B4). |
| Zero force push (history stays resolvable) | The three revisions above resolve through `development`. `b286cac6d` resolves only while its branch exists (B4). No force push was used for this change. |
| No required gate bypassed | This change: commit hooks and `igx_gov ticket` ran, nothing skipped. Campaign-wide: **not established**, see B5. |
| Independent qualification evidence | **Missing**, see B3. |

## Blockers

Owners are vocabulary ids chosen by the area of what is missing; no person is assigned.

| Blocker | What is missing | Owner |
|---|---|---|
| B1 | strict startup failure releases the admission boundary | `PROD-Q` |
| B2 `test_harness_01_...` | classification of the runtime tool invoker reference files | `DOMAIN:TOOLS` |
| B2 `test_pb_s13_...` | close failure surfaced by the serving command | `ARCH-FREEZE` (holds the command) |
| B2 `test_replay_x_...` (3) | production delta and counters reconciled | `ROADMAP-REPLAY-X` |
| B2 `test_xd12_...` | domain check mapping for a PDC-touched module | `PDC-X` |
| B3 | evidence from a session that did not implement | `QUAL-X` |
| B4 | rerun on a `development` revision | `PROD-Q` (implementing session of T-IGX-307-A) |
| B5 | audit of gate bypass across the campaign | `QUAL-X`, in EC-23 |

Details:

- **B1 — startup failure keeps the process alive.** After
  `test_launcher_owned_lifespan_attachment_failure_releases_writer_lease` one non-daemon
  `dependency-admission-boundary` thread remains, on a revision that contains the `T-IGX-262-A` fix (#1115).
  Path: `create_governed_contractor_strict_production_asgi_app` → `build_harness_host_runtime` →
  `build_declarative_invoker_for_application_host` → `materialize_tool_dependency_attempt_boundary`;
  when attaching the lifespan fails afterwards, nothing closes the boundary.
- **B2 — red qualification gates** on `b286cac6d`: `uv run --frozen --no-sync pytest -q --tb=line` over
  `tests/qualification/harness_01/test_harness_01_gates.py`,
  `tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`,
  `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py`,
  `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py` → exit 1, **6 failed, 66 passed**:
  `test_harness_01_runtime_tool_invoker_reference_files_are_classified`,
  `test_pb_s13_uvicorn_normal_return_surfaces_close_failure`,
  `test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`,
  `test_replay_x_b6_r2_reconciliation_zero`, `test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`.
- **B3 — independent evidence.** The implementing session cannot supply it.
- **B4 — the result is not on `development`.** The repaired fixture is not there yet, so the 85-test result
  cannot be produced on a `development` revision. Rerun both commands on `development` after this change merges.
- **B5 — gate bypass across the campaign is not audited.** No record covers every merge into the candidate;
  it belongs to the joint qualification (EC-23).
