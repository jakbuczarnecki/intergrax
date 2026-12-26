Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W7-06 - controlled experiments, promotion and rollback (phase A candidate)

State: candidate prepared in phase A on `ce57c4fe16`. No test was run. **No host calls the wiring** and nothing is
activated. No owner agreement is recorded (promotion authority: AHS-XP-04), so `runtime/adaptive/**`,
`runtime/governance/**`, `experiments/**` and the existing wirings are unchanged. Not qualified.

`AD/` = `intergrax/runtime/adaptive/`, `GOV/` = `intergrax/runtime/governance/`, `AS/` = `intergrax/applications/_shared/`.

## 1. What the candidate adds

`wire_controlled_promotion` (`AS/controlled_promotion_wiring.py`) composes existing owners for one tenant,
workspace and task class. It adds no store, lifecycle or decision authority; it only orders the owner calls.

| Step | Owner call | Refused with |
| --- | --- | --- |
| `start` | `require_issued_package`, `AdaptationExecutor.shadow`, `ExperimentSession.register` | `scope_mismatch`, `not_issued`, `already_started`, `no_rollback_baseline` |
| `record_shadow`, `record_canary` | caller bounds; `ExperimentSession.link_run` | `quality_gate_missing`, `quality_gate_failed`, `contaminated_data`, `scope_mismatch` |
| `start_canary`, `routes_to_candidate` | `AdaptationExecutor.canary`, `should_route_canary_traffic` | `shadow_skipped` |
| `promote` | `StageApprovalStorePort.verify`, the W7-05 adapter, `AdaptationExecutor.apply` (compare-and-set on the baseline), `revoke` | `shadow_skipped`, `canary_skipped`, `approval_missing`, `approval_refused`, `self_approval`, `active_version_changed`, `trial_closed` |
| `rollback_on_regression` | `AdaptationExecutor.rollback`, `ExperimentSession.decide` | `active_version_changed`, gate and contamination reasons |

- The flow verifies the approval for every proposal. AHI itself consults approval only when the loop requires
  a human (`AD/promotion_authority.py:111`).
- Self-approval: the approver may not be the proposing engine, the experiment producer or the requester.
- A failed gate or contaminated data ends the trial and returns the candidate to `DRAFT`; the active pointer is
  never touched before `promote`.
- Thresholds (U-07 open) and the excluded held-out or final-population identifiers are caller-supplied. No
  held-out content was created or read. The exclusion check matches run ids, case ids and the report reference.

## 2. Host call that would enable it

```python
promotion = wire_controlled_promotion(
    scope=PromotionScope(tenant_id, workspace_id, task_class),
    experiments=ExperimentSession(experiments_db=path, tenant_id=tenant_id, workspace_id=workspace_id),
    approval_store=SQLiteStageApprovalStore(approval_db_path),
    proposal_store=SQLiteProposalStore(profile.proposal_store_path),
    profile_version_store=wiring.profile_version_store,
    pointer_store=wiring.pointer_store,
    mutation_store=SQLiteAdaptiveProfileMutationStore(profile.adaptive_profile_db_path),
    shadow_bounds=..., canary_bounds=..., production_bounds=..., excluded_identifiers=...,
)
trial = promotion.start(package, evidence=BaseEvidence(...), hypothesis=..., producer_id=...)
```

The host runs the shadow and canary work, passes each `StageMeasurement`, obtains the approval reference from
`grant`, and feeds production measurements to `rollback_on_regression`.

## 3. Owner changes needed

| Owner | File | What | Why |
| --- | --- | --- | --- |
| AHI | `AD/profile_promotion.py` | durable `ProfileEvidenceStore` and gate results | apply after a restart is refused (fail closed) |
| AHI | `AD/adaptation_executor.py` | make shadow, canary, gate and approval order mandatory in the owner | a caller holding the executor can bypass this flow, including apply from shadow |
| AHI | `AD/adaptation_executor.py` | bind workspace to versions and pointers | workspace is checked only by the flow and the approval scope |
| AHI | `AS/adaptive_wiring.py` | accept host approval and evidence stores | the host executor stays on in-memory ones |
| Governance | `GOV/sqlite_stage_approval_store.py` | consume an approval atomically with apply | `revoke` follows apply; a crash between them leaves it usable until expiry |
| Experimentation | `experiments/workflow.py` | record measurements and thresholds on the experiment | only run ids and the decision persist |
| AHI, Governance | acceptance of AHS-XP-04 and AHS-XP-07 | recorded owner agreement | none recorded |

## 4. Limits

- Gate results are memory only. After a restart the trial cannot resume (`already_started`) and the version stays
  in shadow or canary until the AHI owner returns it to `DRAFT`.
- Measurements are trusted as the host reports them; the flow does not run or re-evaluate the experiment.
- A first version cannot be promoted through this flow: there is no prior version to restore.
- After a crash during apply or rollback the host must run `reconcile_activations`.

## 5. Phase B runs

- `tests/unit/applications/test_iis_w7_06_promotion_rollback.py` and
  `tests/unit/applications/test_iis_w7_05_durable_adaptation.py`.
- AHI promotion and rollback tests in `tests/unit/runtime/adaptive/` (promotion authority, activation
  consistency, evidence).
- A host run with a real shadow and canary evaluation and an induced regression; independent review; owner
  agreements. Rollback of the candidate: do not call the wiring, or revert the commit.
