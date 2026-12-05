# T-IGX-115-D — ARCH-FREEZE KR-17 pymongo import outside the declared opens

## Scope

Known red KR-17 (disposition FIX). State and exact write set: plan sections 1 and 2.

## Plan digest

Plan digest: b69e2590d3bdd8e4fd77181e31fefc18e3ce25bcf7ce7bf08e875c6ca4a478b9

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-115-D.md`](plans/PLAN_T-IGX-115-D.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: b69e2590d3bdd8e4fd77181e31fefc18e3ce25bcf7ce7bf08e875c6ca4a478b9

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-115-D, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:55+01:00
Delegation: governance/tickets/T-IGX-115-D.md@4aec00d6db5c6f9bd6dcf60fd1c245333ebf3356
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

State note: implemented on branch `af-impl-kr`; `pymongo.errors` import moved into `mongodb.opens`; the two write-set files also got the ruff and format fixes the commit gate requires. `ruff check` on the whole directory and `test_mongodb.py` keep pre-existing findings outside this ticket. Live MongoDB not proven. Independent review pending.

## Evidence

Base: `3da2fec104c019ac64356009a0e2681261e20e63`. Outputs are local and untracked.

| File | Command | Result | SHA-256 |
|------|---------|--------|---------|
| `.tmp/proof/115-D/red.txt` | `uv run pytest tests/unit/runtime/integrations/test_document_store_vendor_category_cutover.py -q` | red: 1 failed (test_vendor_sdk_imports_stay_inside_provider_packages: pymongo import in mongodb.client), 13 passed | `4a7b75c075757a074728db4fed9628efed9420ae15f1b3c3e1119489b385d60e` |
| `.tmp/proof/115-D/green.txt` | `uv run pytest tests/unit/runtime/integrations/test_document_store_vendor_category_cutover.py -q` | green: 14 passed | `85b33446ed64c1daf5c849f43012bc8ece2465d8045bc54be00fac5dfcd3bcca` |
| `.tmp/proof/115-D/ruff.txt` | `uv run ruff check intergrax/integrations/providers/document_store/mongodb` | 7 errors, all in files outside the write set (22 on base, ruff-base.txt); client.py and opens.py are clean | `7e341ab77efc8e314bdd4c669378addbbe4c48c00f7a7e39428fc03180bb0e4b` |
| `.tmp/proof/115-D/mongodb.txt` | `uv run pytest tests/unit/integrations/providers/document_store/test_mongodb.py -q` | extra regression: 26 failed, 12 passed; same totals on base files (base-mongodb.txt): integration wrapper API reds, not caused here | `5ab67f156cedcb309fb0457be5a6613f4e2f54a69972ca05e9d413ba4eafba8d` |
