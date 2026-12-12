# T-IGX-213-A | enterprise campaign: model admin surface, restore evidence gate, W4 document corrections

Mandate: governance/mandates/M-003.yaml
Implementer session: local_0dc738d1-e908-4814-a40c-3b93f86c92de

## Scope

- EC-11 (review finding on #1044): the public Ollama client factory exposes model administration only.
- EC-10: the FRZ evidence-test existence check verifies every cited name, not only the first.
- EC-09: document corrections for EQOA-A4-038, A4-041, A7-006, A8-009 (partial) and A8-018 (partial). The W4
  accounting records are unchanged.

## Test contract

- `uv run pytest tests/unit/multimedia/test_ollama_model_admin_surface.py tests/unit/architecture/test_rw_gates_gate_completeness.py`
- `uv run pytest tests/qualification/state_x/test_state_x_final_parent.py tests/unit/docs/test_check_docs_domain_pairs.py`

## Write set

- `intergrax/llm_adapters/providers/ollama_client.py`
- `tests/unit/multimedia/test_ollama_model_admin_surface.py`
- `tests/qualification/state_x/_state_x_final_parent_qualification_tests.py`
- `docs/project/architecture/`, `docs/project/capabilities/`, `docs/project/maintainers/architecture/`,
  `docs/project/maintainers/qualification/`
- `governance/tickets/T-IGX-213-A.md`

## Out of scope

Roadmap and freeze documents, W4 accounting records, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
