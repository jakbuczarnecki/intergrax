Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W7-05 - durable governance of adaptation decisions (phase A candidate)

State: candidate prepared in phase A on `0b57bdace3`. No test was run. **No host calls the wiring.** No owner
agreement is recorded, so `runtime/adaptive/**`, `runtime/governance/**` and `adaptive_wiring.py` are unchanged.
No production activation. Not qualified.

`AD/` = `intergrax/runtime/adaptive/`, `GOV/` = `intergrax/runtime/governance/`, `AS/` = `intergrax/applications/_shared/`.

## 1. Facts at the base

| Fact | Evidence |
| --- | --- |
| Approval port: `is_approved(proposal_id, tenant_id)`, `record_approval(proposal_id, tenant_id, approver_id)`, `clear` | `AD/policy_learning_approval.py:19` |
| Consulted only for a required human decision, at `decide_promotion` and `apply`; `shadow` and `canary` never ask | `AD/promotion_authority.py:116`, `AD/adaptation_executor.py:112,155,189,213` |
| Apply binds version to the issued draft and to `record.created_by` | `AD/adaptation_executor.py:419` |
| The host wiring builds the approval and evidence stores in memory and takes neither from the host | `AS/adaptive_wiring.py:95` |
| Governance store: durable, exact scope (tenant, workspace, artifact, version, stage), expiry, revoke, refuses approver = requester, keeps only a hash of the reference | `GOV/sqlite_stage_approval_store.py:57,80,148,167` |
| Nothing in `applications/` constructs it, and nothing calls `record_approval` | search of `intergrax/` |

| Record | Store | Survives restart |
| --- | --- | --- |
| Proposal package | `SQLiteProposalStore` | yes, wired |
| Profile version and lineage (`created_by`) | `SQLiteProfileVersionStore` | yes, wired |
| Rollback identity: active and previous pointer, activation operations | `SQLiteProfileActivePointerStore`, `SQLiteAdaptiveProfileMutationStore` | yes, wired |
| Human approval | `InMemoryPolicyLearningApprovalStore` | **no** |
| Promotion evidence bundles | `InMemoryProfileEvidenceStore`; no durable implementation exists | **no** |
| Stage approval | `SQLiteStageApprovalStore` | yes, not wired |

## 2. What the candidate adds

`wire_durable_adaptation_approval` (`AS/durable_adaptation_approval_wiring.py:90`) returns the existing port,
backed by one Governance approval. It adds no store, record type or promotion path, and it records nothing.

It approves only when the reference verifies in the exact production scope, the profile version
`scope.version_id` belongs to this tenant, task class and artifact type (`scope.artifact_id` = profile artifact
type value), that version was created by the asked proposal, the issued proposal drafts the same version, and
the approver is not the proposing engine. It refuses non-SQLite stores with `IntegrationConfigurationError`.

The version is not encoded in any id: it comes from the approval scope and is joined with the AHI records.

## 3. Host call that would enable it

```python
approval = wire_durable_adaptation_approval(
    approval_store=SQLiteStageApprovalStore(approval_db_path),
    proposal_store=proposals,          # SQLiteProposalStore(profile.proposal_store_path)
    profile_version_store=versions,    # wiring.profile_version_store
    scope=StageApprovalScope(..., stage=StageApprovalStage.PRODUCTION),
    reference=approval_reference,      # returned once by grant(); the caller presents it
    task_class=task_class,
)
executor = AdaptationExecutor(
    profile_store=versions,
    pointer_store=wiring.pointer_store,
    lifecycle_manager=wiring.lifecycle_manager,
    mutation_store=SQLiteAdaptiveProfileMutationStore(profile.adaptive_profile_db_path),
    approval_store=approval,
    issued_ledger=ProposalStoreIssuedLedger(proposals),
    evidence_store=wiring.evidence_store,
)
```

The host composes this second executor itself; `wiring.adaptation_executor` stays on the in-memory approval.
One approval needs one adapter and executor. After a successful apply the host may call
`approvals.revoke(reference, scope)`.

## 4. Owner changes needed

### Adaptive Harness (AHI)

| File | What | Why |
| --- | --- | --- |
| `AS/adaptive_wiring.py` | accept a host approval store and evidence store | host path stays in-memory |
| `AD/policy_learning_approval.py`, `AD/promotion_authority.py` | pass version id, stage and approval reference to the port | today one adapter per approval |
| `AD/profile_promotion.py` | durable `ProfileEvidenceStore` | after a restart apply is refused for missing evidence |
| `AD/adaptation_executor.py` | ask for stage approval in `shadow` and `canary` | no seam for separate stage approvals (AHS-XP-07) |
| `AD/adaptation_models.py` | record who proposed | the requester given to `grant` cannot be checked |
| `AD/adaptation_executor.py` | bind workspace to a promotion | workspace of an approval is matched only against the host's scope |

### Governance

| File | What | Why |
| --- | --- | --- |
| `GOV/sqlite_stage_approval_store.py`, `GOV/contracts/stage_approval.py` | single-use consumption of an approval | an approval stays valid until expiry or revoke |
| owner acceptance of the AHS-XP-07 port | recorded acceptance | none recorded; this candidate does not claim it |

## 5. Oracles and limits

| Oracle | State |
| --- | --- |
| Approval survives reopen; exact proposal and version; rollback after restart | test written |
| Forged, expired, other tenant, workspace or stage, other version, self-approval | test written |
| Replayed promotion | refused by the version lifecycle, not by the approval; test written |
| In-memory store where durability is claimed | test written |

- Rollback returns a version to `DRAFT`. The executor refuses to shadow the same version id again, but a direct
  lifecycle transition back to `SHADOW` would let an unexpired, unrevoked approval be used again.
- The approval binds the version record, not a digest of the proposal package.
- Promotion after a restart is blocked by the in-memory evidence store (fail closed).

Phase B: run `tests/unit/applications/test_iis_w7_05_durable_adaptation.py` and the adaptive promotion tests;
owner agreements; independent review. Rollback of the candidate: do not call the wiring, or revert the commit.
