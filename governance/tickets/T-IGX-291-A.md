# T-IGX-291-A: ADAS governed promotion, activation and rollback (AHE-W6)

Mandate: governance/mandates/M-004.yaml
Implementer session: local_95054fe3-f6c6-43a6-b377-cdd976b2d724

## Scope

AHE-W6-01..06 for ADAS candidates, as far as existing owner ports allow: promotion bound to the
exact candidate, version, scope and approval; mandatory evidence completeness; shadow and canary
stages; compare-and-set activation with operation identity; rollback and restart recovery; tenant,
workspace, poisoning and self-approval negatives. Approval, evaluation and control-plane
authority are consumed through ports and are not implemented here. No production activation.

## Lifecycle state

in_progress

## Write set

- `intergrax/runtime/adaptive/agent_design_search/promotion_contracts.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_evidence.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_journal.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py`
- `governance/tickets/T-IGX-291-A.md`

## Design

- The request is derived from the sealed evidence bundle; a request that differs is rejected.
- `requested_by` is the authenticated principal; the approver is none of its identities.
- Source state is checked before the journal entry, and one operation owns one effect.
- Default ports deny: no approval and no attestations.
- The active pointer moves only through `AdaptiveProfileMutationStore`; every mutation passes the
  control-plane authorization boundary.
- A journal entry is written before the effect; a replay reconciles an applied effect and never
  repeats it. A version is accepted only when its lineage and payload match the evidence.
- Canary routing returns exactly one version per routing key.

## Residuals (need an owner)

- Governance: production `PromotionAuthorityPort` adapter and durable approval records.
- Evaluation / Execution: `PromotionEvidencePort` adapter and the security, shadow and canary runs.
- Host: traffic wiring for `route_canary`; no automatic rollback trigger (verification loop).
- Registration modes A and E (agent registry, tenant binding) are not covered.
- The active profile pointer has no workspace dimension.
- The ADAS archive records no shadow, canary or promoted state.
- AHI integrity obligations remain open for `AdaptationExecutor`.
- Retention, PII scanning, legal hold, purge and evidence export (AHI-ADAS-90).
- W2 candidates have no sealed evidence and cannot be promoted.
- A pending operation that never reached its effect holds that effect: only the same request can
  resume it, and there is no operator release.

## Verification

- `uv run pytest tests/unit/runtime/adaptive` plus the architecture gates that reference `runtime/adaptive`
- `uv run ruff check` and `uv run ruff format` on the write set

## Review

Pending.

Review: PASS @ ae5339211985c37e11aeb5030366098245dbc62c
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
