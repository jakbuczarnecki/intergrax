# ECS-S1-16 Product ownership and integrity binding (R19): evidence record

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16; sections 1.6, 1.9, 1.10)
- Element source: [ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md](../../ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md#ec04-requirements), R19 table
- Tested revision: `38e9470039f09c5166c9295fc9fa484c6537fe5a`, tree `1532203b6b48047bd82a259786bd015c30035992`
  (`git ls-remote origin development` at run time; this record adds only this file)
- Platform: Windows, Python 3.12.11, `uv run pytest`, no xdist, no Docker
- Prior record: [EC19_EVIDENCE_RECEIPT.md](../../EC19_EVIDENCE_RECEIPT.md) (`8ddbff35a`), kept as history; classified
  INVALIDATED by ECS-S5-01, so none of its results is reused here

**Producer verdict: NOT ACCEPTED (partial).** The owner table is complete and the OTLP, P2C and strict GCA lifecycle
results hold. Two R19 elements are not met, the campaign-wide no-bypass element is not established and the independent
qualification statement is pending.

## 1. Owner table

This record assigns and confirms no owner and names no person. Each value is copied from the owner bindings of
EC19_EVIDENCE_RECEIPT.md, unchanged since
[the 2026-12-07 record](../../enterprise_quality_oversight/eqo_closure/runs/ec19/EC19_RECORD.md).
Vocabulary ids come from `enterprise_debt_register/owner_vocabulary.proposed.json` (status `CONFIRMED`, DP-47 a).

| Area | Accountable owner (exactly one) | Existing record |
|---|---|---|
| Observability | `DOMAIN:OBSERVABILITY` | receipt, "Owner bindings"; vocabulary id |
| Compatibility / replay | `COMPAT-X` | receipt, "Owner bindings" (`ROADMAP-REPLAY-X` supplies replay evidence and is not a second owner); vocabulary id |
| W4 | `EC-09 / B2 owner` | requirement trace, rows `EQO-W4-01..05` and `EQO-W4-CLS`; receipt, "Owner bindings" |
| Evidence debt | `QUAL-X` | receipt, "Owner bindings"; vocabulary id |
| Strict GCA | `PROD-Q` | receipt, "Owner bindings"; vocabulary id |

Limit of the W4 row: `EC-09 / B2 owner` is a stage-level owner reference, not a vocabulary id. No record read for this
task maps it to one. The WBS field `Owner role: EQO steward` on the W4 items is a historical delivery role that the
requirement trace does not carry into the product condition.

## 2. OTLP, P2C and strict GCA lifecycle results

Run A, exit code 0 (natural), 98 passed, 1 warning; JUnit SHA-256
`7342d2554d6a84416aceca38e90db62bdd17086089a0e475fd85eb125eeb7cbe`:

```
uv run pytest -q -p no:randomly \
  tests/qualification/enterprise_campaign/s1_02/test_ecs_s1_02_real_collector_lifecycle.py \
  tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py \
  tests/unit/runtime/observability/test_otlp_exporter.py \
  tests/unit/runtime/observability/test_otlp_http_transport.py \
  tests/unit/runtime/observability/test_w5_h1_otlp_dependency_contract.py \
  tests/unit/runtime/integrations/test_otlp_observability_integration.py \
  tests/qualification/enterprise_campaign/s1_03 \
  tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py \
  tests/unit/applications/test_ec_v3_w02_otlp_fail_closed.py \
  tests/unit/applications/test_fc2_otlp_composition_fail_closed.py
```

| Result | Files | Passed |
|---|---|---|
| OTLP (ECS-S1-02 and the OTLP set of the prior receipt) | first six | 70 |
| P2C admission (ECS-S1-03) | `s1_03`, P2C admission | 13 |
| Strict GCA lifecycle (ECS-S1-04) | lifecycle file | 6 |
| Missing OTLP endpoint refused (ECS-S1-04) | the two fail-closed files | 9 |

ECS-S1-04 has no `s1_04` qualification directory; its record names the lifecycle and fail-closed files as its evidence.

Run B, the authenticated strict run (ECS-S1-13): exit code 0, 149 passed, 1 warning. The revision recorded by
ECS-S1-13 (`4deb64a5c`) is a pre-squash branch revision and not an ancestor of `development`, so its evidence is rerun
as the ancestry element requires. The files are those of the three "green" commands in
[ECS-S1-13 EVIDENCE.md](../ECS-S1-13/EVIDENCE.md) without the lifecycle file, which is in run A (149 + 6 = the 155
recorded there):

```
uv run pytest -q -p no:randomly \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_r3_ac3_provenance_and_capabilities.py \
  tests/unit/agents/external_contractor_adapter/test_strict_host_dependency_injection_identity.py \
  tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py \
  tests/unit/applications/governed_contractor/test_prod_q_r1_r5_strict_gca_startup.py \
  tests/qualification/enterprise_campaign/s1_13/test_ecs_s1_13_authenticated_strict_gca_execution.py \
  tests/qualification/enterprise_campaign/s1_12/test_ecs_s1_12_gca_host_governance_composition.py \
  tests/qualification/enterprise_campaign/s1_06/test_ecs_s1_06_policy_bundle_identity_provenance.py \
  tests/qualification/prod_q/test_prod_q_ec05_strict_identity_agreement.py \
  tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py \
  tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py \
  tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_uaep_path.py \
  tests/qualification/prod_q/test_prod_q_ecs_s1_11_governance_input_limits.py \
  tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py \
  tests/unit/runtime/governance/test_post_run_governance_binding.py \
  applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py
```

Fakes at external ports are those disclosed in the ECS-S1-02, S1-03 and S1-13 records.

Run C, required qualification gates (the files red in the prior receipt): **exit code 1, 79 passed, 4 failed.**

```
uv run pytest -q -p no:randomly --tb=line \
  tests/qualification/harness_01/test_harness_01_gates.py \
  tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py \
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py \
  tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py
```

- `test_replay_x_prod_delta_empty_since_dup_x`
- `test_replay_x_closure_counters_computed`
- `test_replay_x_b6_r2_reconciliation_zero`
- `test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`: 2 modules map to no check, for example
  `intergrax/runtime/diagnostics/document_store_problem_persistence.py`, `.../problem_lifecycle.py`

This record changes no code or test, so the four failures are pre-existing on the tested revision. They are not
repaired here.

## 3. R19 element record

| # | Binding element | State | Evidence |
|---|---|---|---|
| 1 | Write set: no scope exclusion or unaccounted product change (C10, C12) | **Not met** | Run C: replay production delta since the DUP-X pin and its counters; two PDC-touched modules without a domain check. |
| 2 | Required quality and security gates pass | **Not met** | Run C exit 1. CI part below. |
| 3 | Result at an identifiable revision | Met | Revision and tree above. |
| 4 | Results traceable to their revision | Met | Revision, commands, exit codes and counts in section 2. |
| 5 | Qualified code and evidence on the integration branch (C21) | Code: met. This record: only once merged | `38e947003` is the head of `origin/development`. |
| 6 | Evidence bound to the published revision (C11) | Met | `git ls-remote origin development` returned the tested revision. |
| 7 | Evidence revisions are ancestors, or rerun | Met | `git merge-base --is-ancestor <sha> HEAD` exit 0 for `893ad988b`, `33214c615`, `73591e5d2`, `f581b4321`, `8ddbff35a`, `a3ca48420`, `b1eac1bef`, `da692d36e`, `11896252c`, `67c506525`. Exit 1 for `4deb64a5c` (rerun, run B) and `b286cac6d` (superseded by the 2026-12-08 receipt, rerun in run A). |
| 8 | Qualified history stays resolvable | Met | The ancestor revisions of row 7 resolve through `development`; no result here depends on the two others. |
| 9 | No required gate bypassed | This change: none skipped. Campaign-wide: **not established** | No record read for this task audits every merge into the tested revision; the prior receipt left it to `QUAL-X` in EC-23. |
| 10 | Independent qualification evidence exists | **Pending** | Section 4. |

CI on the tested tree: pull request #1578 head `ff56f50c5` has the same tree as `38e947003`. Its checks `ci-smoke`,
`governance-fast`, `governance-policy-pin`, `governance-changes`, `adas-tests`, `boundary-gates`, `held-path-freeze`,
`arch-freeze-manifest-drift`, `enterprise-debt-register` and `ent-audit-pr-gate` succeeded. Skipped jobs (among them
`ci-enterprise`, `gate-tests`, `gate-closeout`) are not counted as passed. The run C files are not shown green by
these checks.

### Blockers

| Element | Missing | Owner (from the prior receipt) |
|---|---|---|
| 1, 2 | the three replay-x gates | `ROADMAP-REPLAY-X` |
| 1, 2 | domain check mapping for the PDC-touched modules | `PDC-X` |
| 9 | audit of gate bypass across the campaign | `QUAL-X`, in EC-23 |
| 10 | independent statement | a party other than the producer |

## 4. Independent qualification statement

**Status: PENDING.** To be written by a party independent of the producer of this record (invariant Q2), bound to an
exact revision. The producer of this record writes nothing here. Points it has to decide:

1. Runs A, B and C reproduce at the stated revision with the stated exit codes and counts.
2. `EC-09 / B2 owner` satisfies "exactly one accountable owner" for W4, or the owner authority has to give an id.
3. The element states of section 3, and the independent acceptance of the dependency results (ECS-S1-01, 02, 03, 04,
   13), which this record does not claim.
