# PLAN T-IGX-078-C — Nexus typed exposure payload and colocated drain (FRZ-TYP-01, FRZ-TYP-03, FRZ-RPL-04)

**Status:** DRAFT — IMPLEMENTATION AUTHORITY REQUIRED. No `Approved:` line.

**Owner ticket:** T-IGX-078-C (lane K1-B, WL-K1-B-02). **Rows:** FRZ-TYP-01, FRZ-TYP-03, FRZ-RPL-04. **Operator context:** Q-WF-04 (EBH-6 Q2-D2); OD-AF-CLOSE-B3 permits inverting `tests/qualification/ebh_6/_q2d2_technical_qualification.py` and `tests/qualification/ebh_6/test_ebh_6_q2d2_dual_path.py` together with the product fix, after independent review — not before plan approval.

## Purpose

Remove `[object]` erasure from the Nexus decision-exposure path and bind colocated serving drain through a narrow structural protocol. Preserve HITL continuation, graph-final authority, tenant binding, attempt identity, exposure selection, serialization semantics, and accepted / resolution / unevaluated variants.

## Typed exposure (FRZ-TYP-01, FRZ-TYP-03)

In `intergrax/runtime/decision_exposure_mapping.py`:

- Input: `DecisionFlowResult[T]`; output: `AuthoritativeDecisionExposure[T] | None`.
- Preserve generic payload through `TypeVar T` (no erasure to `object` on the authoritative path).

Graph-host Nexus uses `AgentExecutionResult` as the concrete payload type.

Product paths to align (remove redundant `DecisionFlowResult[object]` casts; do not replace with `Any`, `# type: ignore`, or unjustified casts):

| Path |
|---|
| `intergrax/runtime/nexus/orchestration/nexus_decision_exposure.py` |
| `intergrax/runtime/nexus/nexus_loop.py` |
| `intergrax/runtime/nexus/orchestration/task_finisher.py` |
| `intergrax/runtime/nexus/orchestration/graph_runner.py` |
| `intergrax/runtime/task/task.py` |

Collector, producer, resolver, and task result must carry a consistent payload type end-to-end.

## Drain (FRZ-RPL-04)

In `intergrax/applications/_shared/colocated_serving_runtime_composition.py`, replace dependency on a concrete deployment-adapter class with a structural `Protocol` exposing:

- `begin_drain` (existing parameter and return types unchanged);
- `begin_drain_for_bound_serving_unit` (existing parameter and return types unchanged).

Thread the typed drain contract through:

- `intergrax/applications/_shared/production_lifecycle.py`
- `intergrax/applications/_shared/strict_production_serving_launcher.py`

Missing or incompatible drain capability must continue to raise the existing domain refusal (no silent pass-through). Lifecycle semantics are unchanged.

## Write set (exact)

| Path | Intent |
|---|---|
| `intergrax/runtime/decision_exposure_mapping.py` | Generic mapper contract |
| `intergrax/runtime/nexus/orchestration/nexus_decision_exposure.py` | Typed exposure seam |
| `intergrax/runtime/nexus/nexus_loop.py` | Typed exposure seam |
| `intergrax/runtime/nexus/orchestration/task_finisher.py` | Typed exposure seam |
| `intergrax/runtime/nexus/orchestration/graph_runner.py` | Typed exposure seam |
| `intergrax/runtime/task/task.py` | Task result exposure typing |
| `intergrax/applications/_shared/colocated_serving_runtime_composition.py` | Drain protocol |
| `intergrax/applications/_shared/production_lifecycle.py` | Drain wiring |
| `intergrax/applications/_shared/strict_production_serving_launcher.py` | Drain wiring |
| `tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py` | **New** — NT-WF-B01..B06 |
| `tests/unit/applications/test_wf_colocated_drain_protocol.py` | **New** — NT-WF-C01..C05 |
| `tests/qualification/ebh_6/_q2d2_technical_qualification.py` | Invert with product fix (OD-AF-CLOSE-B3) |
| `tests/qualification/ebh_6/test_ebh_6_q2d2_dual_path.py` | Invert with product fix (OD-AF-CLOSE-B3) |

## Out of write set (unauthorized extension)

- Numeric typing baseline or ratchet counts without separate settlement (T-IGX-051-G); no removal of historical baseline files without approved write-set amendment.
- `intergrax/contracts/evaluation_contracts.py` and evaluation-scenario contract tests (no additional specification).
- `governance/qualification/**` promotion; FRZ status rows; independent PASS / PASS_CANDIDATE promotion.

## Acceptance — NT-WF-B01..B06

1. No `object`-typed Nexus exposure annotation on the authoritative path.
2. Generic mapper preserves accepted payload.
3. Resolution / unevaluated semantics preserved.
4. `PENDING_HUMAN` remains non-terminal.
5. Collector and resolver preserve typed payload.
6. Task result preserves exposure.

## Acceptance — NT-WF-C01..C05

1. No concrete-adapter `isinstance` check for drain binding.
2. Structural drain implementation accepted.
3. Normal drain preserves revision and serving-unit identity.
4. Emergency missing-revision path preserves bound unit.
5. Invalid drain capability is refused.

## Verification (post-approval)

- `uv run pytest tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py tests/unit/applications/test_wf_colocated_drain_protocol.py -q`
- Adjacent regression per RW-PLAN for FRZ-TYP and FRZ-RPL rows (including EBH-6 paths only after inversion lands with the fix).

## Dependencies

- Plan approval before any product or test implementation.
- EBH-6 qualification inversion only with the corresponding product fix (OD-AF-CLOSE-B3); do not promote to independent PASS in this ticket.
