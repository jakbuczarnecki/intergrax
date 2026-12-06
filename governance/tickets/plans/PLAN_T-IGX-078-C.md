# PLAN T-IGX-078-C — Nexus typed exposure payload and colocated drain (FRZ-TYP-01, FRZ-TYP-03, FRZ-RPL-04)

**Status:** apart from this line and "Red-first record (original scope)", the sections before Amendment A1 were approved under an earlier digest (ticket `Approved:` line of 2026-11-29) and their product change is landed on `development`; that approval does not cover this digest. At drafting, Amendment A1 is not implemented. Signing condition: A1.3 item 1. Signature and lifecycle state are recorded in the ticket, not in this file.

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

## Red-first record (original scope)

Source: the ticket checkpoint; the run was not repeated while amending this plan.

| Row | Prefix | Pin | Overlay | Status |
|---|---|---|---|---|
| FRZ-TYP-01, FRZ-TYP-03 (NT-WF-B01) | `db7821d4ac70d21178645e12de88072d78acec9a` | fix `2fbd21617f8271f256c0a6d1531c93a0bd747cbe` | only `tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py` | B01 red at prefix, green at fix |
| FRZ-RPL-04 (NT-WF-C01..C05) | — | — | — | `RED_FIRST_OUT`; no red-first claim |

NT-WF-B03..B06 were added later (`b0f10c1809a3ee777b7f391100926cfd5ac007d8`) and carry no red-first claim. The ticket checkpoint records 26 tests passed.

The repository pytest plugin isolates cache and basetemp per invocation, so no cache or basetemp option is passed. Procedure to repeat the B01 record: a detached worktree (per `/igx-worktree`) at the prefix, overlaid with only the test file as of the fix commit; `uv run --frozen pytest tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py`; expected: NT-WF-B01 fails at the prefix and passes in the same command at the fix.

## Dependencies

- Plan approval before any product or test implementation.
- EBH-6 qualification inversion only with the corresponding product fix (OD-AF-CLOSE-B3); do not promote to independent PASS in this ticket.

## Amendment A1 — typing baseline refresh (WL-K1-B-02) (2026-12-04)

**Status:** it grants no write authority until the amended plan digest is approved.

### A1.1 Why

T-IGX-051-G Amendment A1, 7.8, fixes the landing order 051-F, 051-G, 078-C and gives the later baseline refresh to T-IGX-078-C, which must carry the new TYP-05 key. This plan currently excludes the numeric typing baseline ("Out of write set", first bullet) and `governance/qualification/**`.

### A1.2 Write set addition (exact)

| Path | Intent |
|---|---|
| `governance/qualification/typ_ratchet_baseline.v1.json` | Refresh at the recorded pin (WL-K1-B-02) |

For this one file only, A1 supersedes the "Numeric typing baseline or ratchet counts" bullet and the `governance/qualification/**` bullet of "Out of write set". All other exclusions stay, including promotion, FRZ status rows and PASS / PASS_CANDIDATE. No script, test or product path is added.

### A1.3 Preconditions

1. T-IGX-051-G Amendment A1 is approved under plan digest `d6c4e14ef1b598f12612c7172c1cd69ef21334596e70396dc1de54e08fdf5e26`. Operator Decision 2, C3 and the Decision 3 delegation name the earlier digest `4c27504959663521468b52eb91a13c5821c70c26620014a8ecf9028c7aa62dfa`, which this digest replaces; neither is an approval of it, so it needs its own approval on exactly this digest (by the Operator, or by a delegate under `AF_STANDING_SIGNING_DELEGATION_RECORD.md` when its conditions hold). This plan digest is signed only if that 051-G digest is signed in the same batch. Without that approval the refresh does not start.
2. T-IGX-051-F and T-IGX-051-G (with that Amendment A1) are landed on `development`.
3. No concurrent change to `intergrax/contracts/**` is being integrated while the refresh is prepared.
4. The pin is the measured tree: the 40-hex HEAD of the T-IGX-078-C branch after the 078-C fix, with item 2 contained in it (if no product fix is needed, the branch HEAD before the baseline edit). It is not a `development` commit measured before 078-C's own edits. It is recorded before measuring.

### A1.4 Refresh rules

- Values come only from `scripts/maintenance/measure_frozen_contract_typ.py --json` and `scripts/maintenance/measure_frozen_contract_typ05.py --json` at the pin. No hand-chosen counts.
- Refreshed: `recorded_at_head`, `metrics`, `file_fingerprints`, `typ05.files`, `typ05.totals`, including `typ05.totals.string_keyed_dispatch_tables` (added by 051-G; no measuring script produces it before 051-G lands) and its per-file values.
- Carried: `schema_version`, `baseline_metadata.typ05_reduction_target` (added by 051-G), `baseline_metadata.mechanical_at_fc2ccb73_pin`, `baseline_metadata.operator_packet_any_object_pending`. `baseline_metadata.authority`, `operator_choice` (added by 051-G) and `approval_ref` (added by 051-G) follow the Operator's P-1b ruling as landed by 051-G.
- Ratchet only: none of `metrics.any`, `metrics.object`, `metrics.getattr`, `metrics.setattr`, `metrics.hasattr` and no `typ05.totals` key may be higher than in the baseline present at the pin before the refresh. Any increase stops the work and returns to the Operator with the file-level delta. `metrics.files_scanned` is an inventory count: it is refreshed as measured, may grow and is not ratcheted.
- The measured counts are shown to the Operator for a one-word confirmation before merge (Decision 1, P-1b).

### A1.5 Verification

1. `uv run pytest tests/unit/architecture/test_rw_typ_ratchet_baseline_unchanged_passes.py tests/unit/architecture/test_rw_typ_ratchet_new_any_fails.py tests/unit/architecture/test_rw_typ_ratchet_new_object_fails.py tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py -q`
2. `uv run python scripts/maintenance/check_frozen_contract_typ_ratchet.py` exits 0.
3. `uv run pytest tests/qualification/ebh_6/test_ebh_6_q2d2_dual_path.py tests/unit/architecture/test_nt_rpl_red_first_probes.py tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py tests/unit/applications/test_wf_colocated_drain_protocol.py -q`
4. `uv run python -m scripts.governance.igx_gov ticket`
5. Independent review compares the refreshed JSON with a re-measurement at the pin.

A baseline refresh is not red-first evidence and none is claimed.

### A1.6 Escalation triggers

A needed edit to any path outside A1.2; a value increase (A1.4); a test that pins old counts or the old head; a measurement script that does not emit a carried or refreshed key.

### A1.7 Operator rulings (closed)

Operator decision B11 (`docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`):

- Q-078C-A1-01: the refresh holds the ratchet ceilings at the pin (A1.4). This replaces the ticket scope target "357 / 11 / 10"; no reduction work is part of this ticket and A1 authorises no product reduction.
- Q-078C-A1-02: `baseline_metadata.authority` stays as landed by 051-G.

The write set of this plan ("Write set (exact)" and A1.2) is exact; it supersedes the ticket wording that calls the candidate write set indicative.
