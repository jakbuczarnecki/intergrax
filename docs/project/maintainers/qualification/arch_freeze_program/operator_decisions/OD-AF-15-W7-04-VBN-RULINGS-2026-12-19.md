# DECISION - OD-AF-15 (W7-04) PT-VBN rulings

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-15-W7-04-VBN-RULINGS-2026-12-19 |
| **Stage** | ARCH-FREEZE AFS-W7-04 |
| **Basis** | Operator chat reply "tak" on 2026-12-19 to the question "Czy zatwierdzasz rekomendacje 1-5 dla W7-04?" in the orchestrator chat (Claude Code). Ratification of this record is the Operator's merge. |
| **Date** | 2026-12-19 |
| **Transcribed by** | AFS-W7-04 implementer, on the orchestrator's instruction |

Note on the ID: the register row `OD-AF-15` (closure text and acceptance of the FRZ promotions, OPEN) is a different decision. This record keeps the label OD-AF-15 requested for W7-04 and is cited by its full Record ID; it does not decide, close or alter that row.

## Status

DECIDED (Operator approved rulings R1-R5, 2026-12-19)

## Statement

These are Operator rulings (I-9), recorded by the orchestrator on the Operator's instruction. They do not supply the independent PT-VBN verdict; that verdict is given by AFS-W7-04. The rulings come from the independent PT-VBN audit at M3' `4ca3faaa6c935424ecfb4ac027ae6222317cb412` (2/7 PASS before the rulings; 2.5 and 2.6 blocked on a replay). They unblock VBN sections 2.2, 2.4 and 2.7 of `AFS_W5_10_VBN_DOSSIER_FINAL.md`. Rulings 1 and 2 are the ones proposed in its "Pending Operator" section (l.170-175).

## Decision

1. **R1 - SQLite single writer.** Recorded as a scoped fixed substrate. Claim: single-node, single writer; multi-instance use is outside the claim. `intergrax/hosting/instance/file_guard.py` is the only instance guard. A per-touchpoint fail-closed guard is not claimed, which narrows the EX-G-01 / EDER-D-0309 wording accordingly. Independent ratification is at AFS-W7-04.
2. **R2 - In-memory graph defaults.** Recorded as a scoped fixed substrate.
   - Scope: process-local default graph stores.
   - Guarantees: single-process only.
   - Exclusion: no multi-instance or multi-process sharing claim.
   - Review policy: re-review at any change of the graph store port or its defaults, or at a multi-instance claim.
   - Independent ratification is at AFS-W7-04.
3. **R3 - PDC-D3-R019 / `LLMProfile.lab()`.** The silent Ollama fallback on the PRODUCT live-routing path is a recorded limitation outside the ARCH-FREEZE claim. Code paths: `intergrax/llm_adapters/contracts/llm_profile.py:108-110` and `intergrax/applications/_shared/llm_routing_wiring.py:99-108`. Rationale: a product fix after M3 would return the campaign to W6/W7 under I-2. A post-freeze fail-closed fix is tracked as DF-055. The auditor's partial classification is recorded:
   - DEFAULT_MODEL constants: N/A with evidence (adapter-owned).
   - RAG default embedding provider: fixed (fails closed).
   - A4-018: fixed. Evidence: the sanctioned provider package only, plus the negative gate `tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py`.
4. **R4 - SQLite V-01..V-04.** Unversioned stores and no migration framework are accepted as recorded limitations of the single-node claim (VBN dossier section 3.2).
5. **R5 - Extensibility promise.** Withdrawn for `application.composition_root` and `prodq.colocated_runtime_adapter_isinstance`. Both are classified fixed/internal per dossier l.71.

## Evidence

- `docs/project/maintainers/qualification/arch_freeze_program/AFS_W5_10_VBN_DOSSIER_FINAL.md` (l.71, section 3.2, l.170-175).
- Independent PT-VBN audit at M3' `4ca3faaa6c935424ecfb4ac027ae6222317cb412`.

## Not decided here

No independent verdict (AFS-W7-04 gives it); no change of any code, test, qualification status, FRZ row or the register row `OD-AF-15`; no ENTRY, no CLOSED.
