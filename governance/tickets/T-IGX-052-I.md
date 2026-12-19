# T-IGX-052-I - Post-freeze policy gate: held-path guard activation (FRZ-FRZ-10)

## Owner

AF-CLOSE orchestrator allocation (OP-B, 2026-11-27); not an Operator decision. Opened by T-IGX-078-F as an ownership ticket.

## Scope

FRZ-FRZ-10 is `RED_FIRST_LATER_WAVE` (RED-CLASSES decision 2026-11-26, confirmed 2026-11-27 as OD-AF-CLOSE-B1). Pre-G2 (App V6.3): held-path guard prep before G2. Functional: T-B7-PFP-ACTIVATE (W5). Verification: T-B7-PFP-VERIFY (W8).

The ticket owns:

- the held-path guard, so that after activation a change to a frozen path without an exception record fails the policy gate;
- the planned negative test NT-FRZ-10-1 (`tests/unit/governance/test_pfp_post_freeze_policy_gate.py`, not authored yet).

The candidate write set is listed under this ticket in `docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json`. It is indicative. This ticket grants no write authority: a plan with an explicit write set and its approval are required first.

## Plan digest

Plan digest: 706a350eb87ea87ef4f3aace27e0b549c53d5ec63c0b302b4231c7d29671ee5e

Canonical plan: [governance/tickets/plans/PLAN_T-IGX-052-I.md](plans/PLAN_T-IGX-052-I.md) (DRAFT — no Approved: line).

## Out of scope

Every product, script or test edit until a plan is approved. No FRZ status is changed by this ticket file.

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-4 T-IGX-052-I. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `fe1dc170121da0fab02f851a9a02578501848446d5752d6a01048ff64d1cc922`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 706a350eb87ea87ef4f3aace27e0b549c53d5ec63c0b302b4231c7d29671ee5e

The canonical plan file carries Amendment A1 (held-path guard write set). This digest supersedes the unamended plan digest `fe1dc170121da0fab02f851a9a02578501848446d5752d6a01048ff64d1cc922`; only the digest above is to be signed. Approving it accepts the defaults of A1.9 (B1-B3).

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-052-I, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:50+01:00
Delegation: governance/tickets/T-IGX-052-I.md@fe8f3878905c80b8600151227b0f28774096646f
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Implementer session

Implementer session: local_bcdb9770-f1ae-4829-bcc8-e8e242c63963

## Lifecycle state

quality_gate

State note: Guard, record schema and inactive record implemented on branch `af-impl-s14a` (commits `97f9f071a` red, `f74dd1bd4` green), folded into pull request #880. The ticket is **not complete** until the workflow of step 4 (`T-IGX-115-B`) is on `development`; independent review is open; request R1 to L-03 is open. FRZ-FRZ-10 stays OPEN.

- Implementer: the work was done by session `local_8ae1b3d2-43ce-4f37-af1d-ba38f09a409d`; the `Implementer session` field above names an earlier session that did not implement it and is left unchanged.
- Order: step 1 (`T-IGX-052-J`) is delivered in the same pull request, so it was not yet on `development` when step 3 started (A1.9 Q2 default); the orchestrator directed one package.
- Readings of points the plan leaves open, for the reviewer: a history entry is `{"operator_decision": <path>}`; a committed `ACTIVE` record needs at least one; a denied record history exits 2; a rehearsal exits 1 for any changed held path, covered or not, and 2 for an `INACTIVE` record.

## Evidence

Run output is kept untracked in the implementer worktree under `.tmp/proof/T-IGX-052-I/`.

| File | Command | Result | SHA-256 |
|---|---|---|---|
| `.tmp/proof/T-IGX-052-I/a1/red.txt` | `uv run pytest "tests/unit/governance/test_pfp_post_freeze_policy_gate.py::test_nt_frz_10_1_held_change_without_exception_is_denied" -q` (at stub commit `97f9f071a`) | exit 1: `assert 0 == 1` | `51b28b8f063d947fcc7520fbdcb23109e9306ed459367602ae249c633cfd8fd8` |
| `.tmp/proof/T-IGX-052-I/a1/green.txt` | `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q` (content of `f74dd1bd4`) | exit 0: 64 passed | `4af5e7443e2f54566bf2cf9931f1a2a854b50865ed8012fd4c2c0c3c3858e276` |
| `.tmp/proof/T-IGX-052-I/a1/ruff.txt` | `uv run ruff check scripts/governance/verify_held_path_freeze.py tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | exit 0 | `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` |
| `.tmp/proof/T-IGX-052-I/a1/inactive.txt` | `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` (at `f74dd1bd4`) | exit 0: INACTIVE notice | `13739bea31d005ad2d784a125ad9230d1a269ba55024cf83bb23d587d1ed09c4` |
| `.tmp/proof/T-IGX-052-I/a1/rehearsal_record.json` | input of the rehearsal | ACTIVE, FREEZE_HOLD, `g2_sha` = `AUDIT_BASELINE_2` | `b9c9b59c0be2c7aa159bd6b8e0b06dd927623091f65ea35abd6bebcdbc87f695` |
| `.tmp/proof/T-IGX-052-I/a1/rehearsal.txt` | `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD --rehearsal-record .tmp/proof/T-IGX-052-I/a1/rehearsal_record.json` (at `f74dd1bd4`) | exit 1: 662 changed held paths listed | `b184b8d956328c189f957ef2384b1de2a67eabc87b7228c04065d8817402760a` |
| `.tmp/proof/T-IGX-052-I/a1/igx_gov.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `f74dd1bd4`) | exit 0 | `1bd8b5d476ab377f4fe8d988c2dd78f92e356a14ebf30b0ed80b5458e5dcfbed` |
