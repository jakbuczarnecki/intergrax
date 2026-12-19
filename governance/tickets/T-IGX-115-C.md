# T-IGX-115-C — ARCH-FREEZE KR-16 stale RAG tests

## Scope

Known red KR-16 (disposition FIX). State and exact write set: plan sections 1 and 2.

## Plan digest

Plan digest: c56e20410bdb32d1a641278d9cb1de1502cd25999528b72095e167a52f52e7f0

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-C.md`](plans/PLAN_T-IGX-115-C.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: c56e20410bdb32d1a641278d9cb1de1502cd25999528b72095e167a52f52e7f0

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-115-C, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:55+01:00
Delegation: governance/tickets/T-IGX-115-C.md@4aec00d6db5c6f9bd6dcf60fd1c245333ebf3356
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 3.

## Out of scope

Anything outside the plan write set; register and ledger files; skip, xfail, allowlist or waiver changes; FRZ promotion.

## Implementer session

Implementer session: local_9ee73af9-48a6-47f4-bf89-04dfc1ac82fa

## Lifecycle state

quality_gate

State note: implemented on branch `af-impl-kr`; test-side only. After the tenant_id fix the ingestion assertions also needed the `KnowledgeDocument` fields (`content`, `provenance`). Independent review pending.

## Evidence

Base: `3da2fec104c019ac64356009a0e2681261e20e63`. Outputs are local and untracked.

| File | Command | Result | SHA-256 |
|------|---------|--------|---------|
| `.tmp/proof/115-C/red.txt` | `uv run pytest tests/integration/rag/document_loaders/test_fixture_dataset_ingestion.py tests/integration/rag/document_loaders/parsers/test_image_smart_document_handler.py -q` | red: 3 failed (test_docx_ingestion, test_txt_ingestion: TypeError tenant_id; test_image_handler_builds_parser: RuntimeError), 3 passed, 2 skipped | `31043e52add03f17e991169eece706be5f990a24f936a599bbc84a76f681e57e` |
| `.tmp/proof/115-C/green.txt` | `uv run pytest tests/integration/rag/document_loaders/test_fixture_dataset_ingestion.py tests/integration/rag/document_loaders/parsers/test_image_smart_document_handler.py -q -rs` | green: 8 passed (local env with extras dev-ci, dev-ci-rag, rag-langchain-loaders, parsing-office, dev) | `b46b1268f9a0c45f4fc4a734f97f899af854a7d09c85fd9f96b1c6f1ffe2561c` |
