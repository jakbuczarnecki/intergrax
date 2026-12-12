# EC-19 / R19 evidence receipt (M-003, 2026-12-08)

**Verdict: NOT ACCEPTED (partial).** The OTLP, P2C and strict GCA lifecycle results hold on a `development`
revision with a natural process exit. Required gates are not all green (B1, B2), the qualified revision still has an
unaccounted product delta (B1) and campaign-wide gate bypass is not audited (B3).

Qualified revision: `8ddbff35abe789a6bcb5b5fd13813e4b216762a0`, tree `af48ba85bc250aaf61485d4fcd8235c128b1b444`
(head of `origin/development` when run, clean worktree, Windows). Supersedes the results of
[the 2026-12-07 record](enterprise_quality_oversight/eqo_closure/runs/ec19/EC19_RECORD.md), which stays as history.

Independence: the session that ran these tests changed no product code or test and implemented none of the code
under test. This covers the test results below, not the acceptance of EC-01 or EC-07 as a whole.

## Commands and results

Both commands are `uv run --frozen --no-sync pytest -q -p no:randomly` followed by the paths; run 2 adds `--tb=line`.

| Run | Paths | Exit | Result |
|---|---|---|---|
| 1 | files below | 0 (natural) | 85 passed |
| 2 | gate files below | 1 | 79 passed, 4 failed |

Run 1:

| File | Tests | Result element |
|---|---|---|
| `tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py` | 21 | OTLP |
| `tests/unit/runtime/observability/test_otlp_exporter.py` | 14 | OTLP |
| `tests/unit/runtime/observability/test_otlp_http_transport.py` | 12 | OTLP |
| `tests/unit/runtime/observability/test_w5_h1_otlp_dependency_contract.py` | 5 | OTLP |
| `tests/unit/runtime/integrations/test_otlp_observability_integration.py` | 14 | OTLP |
| `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` | 7 | P2C admission |
| `tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py` | 6 | strict GCA lifecycle |
| `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py` | 3 | strict GCA host smoke |
| `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py` | 3 | strict post-run governance |

Run 2 gate files: `tests/qualification/harness_01/test_harness_01_gates.py`,
`tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`,
`tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py`,
`tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py`.

CI check runs on the same revision: `ci-smoke`, `boundary-gates`, `conformance`, `rag-gate`, `adas-tests`,
`held-path-freeze`, `arch-freeze-manifest-drift`, `enterprise-debt-register`, `governance-policy-pin`,
`ent-audit-fast` and `ent-audit-pr-gate` succeeded; `governance-fast`, `evol-x-b4-preflight` and `ticket-governance`
failed; skipped jobs are not counted as passed.

## Owner bindings

IDs from `enterprise_debt_register/owner_vocabulary.proposed.json` (status `CONFIRMED`; no person is assigned).
Unchanged from the 2026-12-07 record; this receipt assigns and confirms no owner.

| Area | Accountable owner |
|---|---|
| Observability | `DOMAIN:OBSERVABILITY` |
| Compatibility / replay | `COMPAT-X` (accountable); `ROADMAP-REPLAY-X` supplies replay evidence |
| W4 | `EC-09 / B2 owner` (requirement trace rows `EQO-W4-*`); the trace gives no vocabulary id |
| Evidence debt | `QUAL-X` |
| Strict GCA | `PROD-Q` |

## R19 binding elements

| Element | State on the qualified revision |
|---|---|
| No scope exclusion or unaccounted product change (C10, C12) | **Not met** (B1: production delta since the DUP-X pin). |
| Required quality and security gates pass | **Not met** (B1, B2). |
| Identifiable revision; results traceable | Met: revision, tree, commands and exit codes above. |
| Qualified code and evidence on `development` (C21) | Code: met. This receipt: only once merged. |
| Evidence bound to the published revision (C11) | Met: `git ls-remote origin development` returned the qualified revision. |
| Evidence revisions are ancestors | Met for `893ad988b`, `33214c615`, `73591e5d2` and `f581b4321`. **Not met** for the 2026-12-07 revision `b286cac6d`; its tests were rerun here. EVOL-X entry PCD-02 also names a non-ancestor revision (B2). |
| Qualified history stays resolvable | Met for the revisions listed as ancestors. |
| No required gate bypassed | This change: none skipped. Campaign-wide: **not established** (B3). |
| Independent qualification evidence | Met for the run 1 and run 2 results only. |

## Changes since the 2026-12-07 record

- Strict startup failure no longer keeps the process alive (`f581b4321`); the plain `pytest` command exits 0.
- The 85 tests now ran on a `development` revision.
- The tool-invoker classification gate and the serving close-failure gate pass. A Nexus import gate that was red on
  `20d3a9139` passes since `ebc8038ca` (#1216).

## Blockers

| Id | Missing | Owner |
|---|---|---|
| B1 | `test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero` (also blocker B1 of the [EC-08 receipt](EC08_EVIDENCE_RECEIPT.md)) | `ROADMAP-REPLAY-X` |
| B1 | `test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`: 12 PDC-touched modules map to no check | `PDC-X` |
| B2 | `governance-fast`: 9 `test_sdd_delivery.py` fixture failures (fix proposed in open #1215) | EC-24 |
| B2 | `governance-fast` and `evol-x-b4-preflight`: PCD-02 `audit_publication_sha` is not a strict ancestor | `EVOL-X` |
| B2 | `ticket-governance`: `T-IGX-043-C` and `T-IGX-358-A` reported `FAIL` | ticket owners; governance records are outside M-003 |
| B3 | audit that no required gate was bypassed across the campaign | `QUAL-X`, in EC-23 |
| B4 | EC-19 depends on EC-01 and EC-07: no acceptance of either on this revision is recorded | `PROD-Q` |

No Operator-reserved decision (roadmap section 11) is taken or needed by this receipt.
