# AHS-W6-08: production activation position after AHE-G5

Specification: [`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`](../../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md) (AHS-W6-08; contract C-DOC; evidence V-DOC; X-7).

This record states the position in force. It changes no production configuration and takes no decision.

## Position

**Production activation stays prohibited after AHE-G5.**

- **Source:** roadmap [`ADAPTIVE_HARNESS_EVOLUTION.md`](../../plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md), section 14.2 "Decisions reserved to the Operator or the named owner", line 451: "Disposition of the AHI integrity obligations; any production activation (currently prohibited)", reserved to "AHI and Governance owners, Operator".
- **AHE-G5:** accepted for LAB on 2026-12-26 ([decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md)). The acceptance keeps the prohibition.
- **Named scope:** no Operator decision exists that enables production activation for any named scope.
- **Composition:** ADAS promotion is composed for the LAB only.

## What the code refuses (at `8fb79b51f5`)

Paths are under `intergrax/runtime/adaptive/agent_design_search/`. LAB means `INTERGRAX_ENV=dev` and `INTERGRAX_ADAS_LAB=1`; any other value reads as production (`intergrax/memory/contracts/experience_consent.py`, lines 41-57).

| Refusal | Code | Test |
|---|---|---|
| The promotion composition is refused outside the LAB environment; nothing is built | `promotion_composition.py`, lines 147-165 (`compose_lab_adas_promotion`) | `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_05_promotion_composition.py`, line 126 |
| Shadow execution is refused outside the LAB environment, for a tenant not declared LAB, and on a production-mode engine | `promotion_shadow.py`, lines 192-198 (`_require_lab`) | `test_ahs_w6_03_shadow_execution.py` in the same test folder, line 318 |

Both test files are in the ADAS unit folder that R2 evidence u1 ran at this SHA with no failure.

## Limits of this match

The prohibition is a rule. The code supports it, but does not enforce all of it.

- The refusal is made when the LAB composition is built. Inside a LAB composition the `production` stage is not refused: it moves the active pointer of the stores given to that composition.
- `AgentCandidatePromotionBridge` (`promotion_bridge.py`) and `AhiCandidatePromotionAuthority` (`intergrax/runtime/adaptive/promotion_authority.py`) make no environment check of their own. No module in `intergrax/`, `agents/` or `applications/` other than the LAB composition constructs the bridge.
- The host wiring `intergrax/applications/_shared/adaptive_wiring.py` builds the AHI authority only when a composition root supplies `stage_approvals` (lines 132-139); no repository composition root supplies one. The same wiring builds the AHI profile adaptation executor (lines 103-117) without a LAB check. That is the AHI adaptation path, not ADAS candidate promotion; this record did not check what that path may activate.

## What a later decision would have to state

- The named scope: tenant, workspace, application, objective or task class, and artifact type.
- That it is taken by the AHI and Governance owners and the Operator (RM section 14.2).
- The options considered and the consequence of each.
- The composition and stores that may activate, and who may request and who may approve.
- The required evidence, shadow and canary bounds, verification window and rollback condition.
- How the open limits are treated (M-5 of R2; D-1, D-3, D-7, D-8 of the [hardening matrix](AHS_W6_06_HARDENING_MATRIX.md)), and the state of the AHI integrity obligations (RM section 7.6).
- Duration and how it is withdrawn.

No such decision is required for closure (specification, AHS-W6-08 Acceptance).
