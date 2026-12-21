# DECISION - OD-AF-43 (AFS-W7-05) G2 re-pin for the secret tool fix and the product governance change

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-43-G2-REPIN-SECRET-TOOLS-AND-PRODUCT-GOVERNANCE-2026-12-21 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | Precedent: [`OD-AF-39-G2-REPIN-PDCX-INVENTORY-M3P5-2026-12-20.md`](./OD-AF-39-G2-REPIN-PDCX-INVENTORY-M3P5-2026-12-20.md). On 2026-12-21 the Operator answered "tak" to a question that said 1A (secret tools) and 2D (per-agent governance for PRODUCT hosts) change product code and therefore need "one new G2", repeated RB-2 evidence and full CI. The concrete SHA `a07699795568a1778e1e7a49528eaccc4d3ee721` was later put to the Operator and ratified, see Status. |
| **Date** | 2026-12-21 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (G2 re-pin to `a07699795568a1778e1e7a49528eaccc4d3ee721`): Operator chat decision 2026-12-21T12:30:21Z, verbatim question: "Czy ratyfikujesz G2 `a0769979` (OD-AF-43) i zatwierdzasz aktywację RB-2 `IIAC-2026-11-05.1` przy tym G2?"; verbatim answer: "tak". The approval does not cover FCS, M3, ENTRY or CLOSED. The FCS and M3 values `62568be1ca2cd33e0d5365ce842372a41a72ce04` belong to the earlier G2 `eb81d8fd` and are stale for this G2. Publication of this record is not evidence.

## Scope

The AFS-W7-05 branch changes these held paths after the pin `f44172574291fed6d0ed6a34847520c8be439077` (OD-AF-39), so the held-path freeze guard reports FREEZE_HOLD until G2 is re-pinned:

- `intergrax/applications/_shared/declarative_tool_wiring.py`
- `intergrax/applications/_shared/integration_tool_profile.py`
- `intergrax/skills/providers/platform/manifests.py`
- `intergrax/skills/providers/platform/platform.secret_admin/USAGE.md`
- `intergrax/skills/providers/platform/platform.secrets_flags/USAGE.md`
- `intergrax/tools/providers/platform/bundle.py`
- `intergrax/tools/providers/platform/contracts.py`
- `intergrax/tools/providers/platform/service.py`
- `scripts/docs/generate_sk_exp2_usage.py`
- `scripts/maintenance/scaffold_sk_exp4.py`
- `scripts/qualification/pdc_x_requirements.py`

## Proposed G2 re-pin

**G2 = `a07699795568a1778e1e7a49528eaccc4d3ee721`** (proposed), the last commit of this branch that changes a held path; the commits after it change documents, the pin file and the final manifests only. Previous G2 = `f44172574291fed6d0ed6a34847520c8be439077`. The PR lands with a merge commit (`History: preserve`), so G2 stays an ancestor of development. The final manifests are regenerated at this SHA as in the OD-AF-39 re-pin.

## Conditions

- The Operator ratified this SHA in chat (see Status); the sentence that follows is kept as history of the proposal stage. RB-2 evidence, full CI and local tests are collected at the proposed pin and are submitted with the ratification request (RB-2 activation and FCS/M3 on a concrete SHA). They take effect for the freeze only if the Operator ratifies that SHA; if the Operator does not, they are void. Correction (2026-12-21): this replaces the first published wording, "Repeated RB-2 evidence and full CI follow the ratified pin", which did not match the plan the Operator answered "tak" to (set the new G2, run RB-2 evidence, full CI and local tests, then return for ratification). Correction (2026-12-21, after the ratification): this sentence described the proposal stage; the status of this record is RATIFIED, see Status.
- If a held path changes again on this branch, this SHA is void and the pin is redone.
- Acceptance criteria are unchanged.

## Not decided here

RB-2 activation, the R re-bind, FCS, M3, ENTRY, CLOSED, any PASS claim and any qualification status.
