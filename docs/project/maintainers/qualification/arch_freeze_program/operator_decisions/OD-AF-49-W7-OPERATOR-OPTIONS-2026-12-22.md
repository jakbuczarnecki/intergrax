# DECISION - OD-AF-49 (AFS-W7-05) W7 operator options: four decisions in the recommended variant

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-49-W7-OPERATOR-OPTIONS-2026-12-22 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (limitations and trust boundaries accepted during the W7 repair) |
| **Basis** | Decision source: Operator chat 2026-12-22 (2026-12-22T19:06:46Z). Question put to the Operator (Polish, verbatim): "Czy zatwierdzasz wszystkie cztery decyzje w wariancie rekomendowanym?" with the four points listed under **Rulings**; the question said explicitly that the approval does not cover G2, FCS or M3. Answer (verbatim, Polish): "Zatwierdzam wszystkie cztery decyzje w wariancie rekomendowanym". English translation (by the transcriber, not the Operator's words): "I approve all four decisions in the recommended variant." Precedent: [`OD-AF-48-W7-REPAIR-BEFORE-NEW-FREEZE-2026-12-22.md`](./OD-AF-48-W7-REPAIR-BEFORE-NEW-FREEZE-2026-12-22.md). |
| **Date** | 2026-12-22, Operator chat |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (four decisions, recommended variant): Operator chat decision 2026-12-22T19:06:46Z, answer verbatim as quoted under **Basis**. Publication of this record is not evidence.

## Rulings

The limitation texts and return conditions of rulings 1 to 3 are the ones prepared with each variant and put in the named files; they are not words of the Operator.

### 1. Retrieval: explicit source trust score

The retrieval-poisoning filter relies on an explicit source trust score; documents without a score go to review. Stated limitation: the system does not check who wrote the score.

- Limitation and return condition: [`SECURITY_ARCHITECTURE_D1_D8.md`](../../../architecture/satellites/SECURITY_ARCHITECTURE_D1_D8.md) (limitation on PDC-D2-R008 and PDC-D6-R014).
- Return condition: an ingest or source-governance path sets the signal under its own authority, content cannot set or override it, and a test proves that a low-trust source is quarantined end to end.

### 2. Hosts that do not serve

The Legal, Research and Local Workspace hosts do not serve requests today; recorded as a limitation with a return condition. The prepared text also names the Local Workspace background worker, which takes no jobs.

- Limitation and return condition: [`applications/USAGE.md`](../../../../../../applications/USAGE.md) and the three host READMEs.
- Return condition: each host and the worker receives an operator-supplied trust admission composition (trust inputs and qualification records), and deploy, activate and serve (for the worker: activate and take a job) pass through its shipped entry point. Until then, make no serving claim for them.

### 3. Six authority fields as a trust boundary

Six authority fields are accepted as a trust boundary with a return condition; a test guards against further fields. The fields, in `intergrax/contracts/autonomous_work/`:

| Module | Contract | Field | Type |
| --- | --- | --- | --- |
| `worker_configured_capability_execution.py` | `WorkerConfiguredCapabilityExecutionRequest` | `effective_authority_decision` | `EffectiveAuthorityDecision` |
| `worker_configured_capability_execution.py` | `WorkerConfiguredCapabilityExecutionRequest` | `collaborative_authority_scopes` | `tuple[str, ...]` |
| `worker_host_available_capability_execution.py` | `WorkerHostAvailableCapabilityExecutionRequest` | `effective_authority_decision` | `EffectiveAuthorityDecision` |
| `worker_host_available_capability_execution.py` | `WorkerHostAvailableCapabilityExecutionRequest` | `collaborative_authority_scopes` | `tuple[str, ...]` |
| `worker_qualified_capability_resume.py` | `WorkerQualifiedCapabilityExecutionRequest` | `effective_authority_decision` | `EffectiveAuthorityDecision` |
| `worker_qualified_capability_resume.py` | `WorkerQualifiedCapabilityExecutionRequest` | `collaborative_authority_scopes` | `tuple[str, ...]` |

- Guard: `tests/unit/autonomous_work/test_principal_binding.py`.
- Stated limitation: root admission trusts the decision and the scopes as given, so in-process code that builds one can grant. This is not a proof of safety.
- Return condition: admission re-resolves the authority from the admitted identity, or verifies a binding of the decision to principal and scopes, or these objects become reachable from any ingress or plugin that the platform does not trust. Then the entries are removed.

### 4. Compatibility register

The compatibility register gains these two paths:

- `intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py`
- `intergrax/tools/core/run_tenant_handler.py`

This record states the ruling only; the register wording is a separate change.

## Not decided here

The approval does not cover G2, FCS or M3, as the question said explicitly. It covers no ENTRY, CLOSED, PASS claim or qualification status.

## Conditions

- Acceptance criteria are unchanged. Publication of this record is not evidence and no row becomes PASS, closed or PROVEN-ENV by it.
- This ruling is not evidence that any change works. Each change is proven by its own tests and review.
