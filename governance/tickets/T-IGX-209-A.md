# T-IGX-209-A | enterprise campaign: scheduler resume, caption contract, audit header, restore witnesses

Mandate: governance/mandates/M-003.yaml
Implementer session: local_0dc738d1-e908-4814-a40c-3b93f86c92de

## Scope

- EC-21: an enabled long-running scheduler composed without a notification adapter lost every due resume (the notify
  step raises after the claim). The harness wiring now resolves the host adapter, failing at composition for
  STRICT/PRODUCT without a binding.
- EC-11: image captioning goes through `ImageCaptioningAdapter`; the vendor SDK gate covers ollama, anthropic,
  google.genai, mistralai and cohere across `intergrax/`, `agents/` and `applications/`.
- EC-13: the audit report header states the achieved coverage and whether the run was certifying.
- EC-10: the STATE-X-R4-R1 restore consumer witnesses are collected by the test suite.
- EC-09: EQOA-A5-008 (Tier-0 dynamic-import scan covers all of `intergrax/`) and EQOA-A8-019 (docs pair gate fails on
  an unindexed capability architecture file). The W4 accounting records are unchanged.

## Test contract

- `uv run pytest tests/qualification/sched_01 tests/unit/multimedia tests/unit/architecture/test_rw_gates_gate_completeness.py`
- `uv run pytest tests/qualification/ent_audit_x/unit/test_coverage_label.py tests/qualification/ent_audit_x/unit/test_wd_fast_promotion_disclosure.py`
- `uv run pytest tests/qualification/state_x/test_state_x_r4_r1_restore_consumer_convergence.py`
- `uv run pytest tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py tests/unit/docs/test_check_docs_domain_pairs.py`

## Write set

- `intergrax/`, `applications/local_workspace_application/benchmarks/`, `tests/` files of this change
- `scripts/docs/check_docs_domain_pairs.py`
- `governance/tickets/T-IGX-209-A.md`

## Out of scope

Audit baseline re-promotion, roadmap status rows, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
