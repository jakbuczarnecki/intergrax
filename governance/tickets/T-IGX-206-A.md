# T-IGX-206-A | ARCH-FREEZE 076-A: remaining partials A3, B4, D5

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Close the partials of T-IGX-076-A that are free of open pull request files.

- A3: a Milvus client open refuses an injected vector store; an injected store stays an explicit test double.
- B4: the durable wake message is acknowledged only after the task end is recorded; an unrecorded end rejects the
  delivery with requeue.
- D5: a skill policy fragment that declares tool access aborts the composition.

## Test contract

- `uv run pytest tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py tests/unit/applications/test_skill_bridge_wiring.py tests/unit/integrations/providers/vector_store/test_af_a_milvus_weaviate_no_inner_stub.py`

## Write set

- `governance/tickets/T-IGX-206-A.md`
- `intergrax/applications/_shared/skill_bridge_wiring.py`
- `intergrax/integrations/providers/vector_store/milvus/opens.py`
- `intergrax/queueing/worker/dispatcher.py`
- `tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py`
- `tests/unit/integrations/providers/vector_store/test_af_a_milvus_weaviate_no_inner_stub.py`
- `tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py`

## Out of scope

- F3 (explicit effect declaration for every queue handler): the retention handler and the worker wiring are files
  of an open pull request (#1028).
- Recovery of a RUNNING row whose redelivered wake is refused; merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 5932e6ff73d5534d3b2f0706bbca38fab514f66e
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
