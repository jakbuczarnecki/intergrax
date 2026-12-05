# T-IGX-053-H — ARCH-FREEZE W5 PT-S05 GitHub ruleset stage prep

## Scope

WP-12 **PT-S05** (AR-49): `ticket-governance` as a required stage. Part A (before G2): workflow header and contract test. Part B (after PT-S04, human settings): ruleset changes, docs-only PR trial, evidence record. Exact write set in plan section 3.

## Plan digest

Plan digest: 77a48d57d52db0fe9ade1ac5ab6503fbd2bca0ff4d8446a302dadc51f0d6472b

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-053-H.md`](plans/PLAN_T-IGX-053-H.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 77a48d57d52db0fe9ade1ac5ab6503fbd2bca0ff4d8446a302dadc51f0d6472b

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-053-H, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:51+01:00
Delegation: governance/tickets/T-IGX-053-H.md@45ab79af2bf2a6a69587a1586ba1ed8e4ea48e1b
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 5: `uv run pytest tests/unit/governance/test_pt_s05_ticket_governance_workflow.py` behind the pytest lock; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Disabling rollback rulesets without operator note; ent-audit stage promotion without AUD-ENF series; stages S01-S04 and S06.

## Implementer session

Implementer session: local_8ae1b3d2-43ce-4f37-af1d-ba38f09a409d

## Lifecycle state

quality_gate

State note: Part A implemented on branch `af-impl-s14a` from `3da2fec10` (commits `13a80d1d6` red, `7c07f69eb` green); `igx_gov ticket` exit 0 at `7c07f69eb`. The `T-IGX-052-I` guard prep named as a Part A prerequisite is not on that base: it must land before this Part A is merged. Independent review is open. Part B is not started.

## Evidence

Run output is kept untracked in the implementer worktree under `.tmp/proof/053-H/`.

| File | Command | Result | SHA-256 |
|---|---|---|---|
| `.tmp/proof/053-H/red.txt` | `uv run pytest tests/unit/governance/test_pt_s05_ticket_governance_workflow.py` (content of `13a80d1d6`) | exit 1: 1 failed on assertion, 4 passed | `2f0a5cacad14a9532328d794e33e131799dee1760546bb9248c29e08fd46a37f` |
| `.tmp/proof/053-H/green.txt` | same command (content of `7c07f69eb`) | exit 0: 5 passed | `72af6d97e902d4862e2fdb5eaddd673228cd39a19cd9d85503288643ef8f49df` |
| `.tmp/proof/053-H/igx_gov.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `7c07f69eb`) | exit 0 | `f4f75bb2628c387247c81381fb4c32d399b50a9bb7c3084b5306d5af049d19ff` |
| `.tmp/proof/053-H/red2.txt` | `uv run pytest tests/unit/governance/test_pt_s05_ticket_governance_workflow.py` (at `2bcfc2681`) | exit 1: 3 seeded bypass mutations not rejected, 5 passed | `5acd6eb526a683d41f3734068d13a4b0c27b4fa299a4c7b0831d2c7ccf3486fb` |
| `.tmp/proof/053-H/green2.txt` | same command (content of `a29fb14ca`) | exit 0: 8 passed | `172060afe47b6506e92e118325c5cec9307113143b2882047acb6249a610b341` |
| `.tmp/proof/053-H/igx_gov2.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `a29fb14ca`) | exit 0 | `ce8d9eafa393ac98acf19fb90ba2a2110bba17857254ffbef187a952bd8e9afa` |

Review follow-up: the independent review of `eb4e8dda1` (PASS_WITH_FINDINGS, relayed by the ARCH-FREEZE orchestrator session; not G6) asked for exact gate-command matching; done in `2bcfc2681` (red) and `a29fb14ca` (green). The `T-IGX-052-I` guard named in the state note is now part of the same pull request.
