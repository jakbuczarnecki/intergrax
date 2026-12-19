# T-IGX-052-B — ARCH-FREEZE W5 freeze manifests final (T-AF2-MANIFESTS)

## Scope

FRZ-FRZ-05..08 (successor of **T-IGX-050-G** drafts). Part A (before G2): generator plus drift gate script, tests, CI wiring. Part B (from G2, after FCS): final manifests and index under `docs/project/maintainers/qualification/arch_freeze_program/manifests/`. Exact write set in plan section 3.

## Plan digest

Plan digest: 14dc01871cfbeca188a31226bce47cf024499462b51edc077f8b1e91ff8fb4dd

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-B.md`](plans/PLAN_T-IGX-052-B.md). Computed with `scripts/governance/plan_digest.py`; recompute after any plan edit.

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 14dc01871cfbeca188a31226bce47cf024499462b51edc077f8b1e91ff8fb4dd

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-052-B, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-12-04T14:03:50+01:00
Delegation: governance/tickets/T-IGX-052-B.md@fe8f3878905c80b8600151227b0f28774096646f
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Plan section 5: `uv run pytest tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py` behind the pytest lock; drift script `check`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

FRZ promotion; accepting manifests (W7); product refactors for manifest rows; draft generator edits.

## Implementer session

Implementer session: local_8ae1b3d2-43ce-4f37-af1d-ba38f09a409d

## Lifecycle state

quality_gate

State note: Part A implemented on branch `af-impl-s14a` (commits `3b3a580c3` red, `aa9e20de6` green), stacked on the `T-IGX-053-H` and `T-IGX-053-I` Part A commits; `igx_gov ticket` exit 0 at `aa9e20de6`. The `T-IGX-052-I` guard prep is not on the branch base: it must land before this Part A is merged. For review: the finals embed quotes of the residual and FRZ matrix documents, so a later edit of a quoted line makes `check` fail until the finals are regenerated. Independent review of `b7cb69b08`: PASS_WITH_FINDINGS, nothing blocking (relayed by the orchestrator session); it is not G6. Review note (LOW) for SHA ladder editors: once the drift workflow is active, a G2 row that leaves the exact format fails closed on every pull request, for example a second row starting with `| G2 |`, `**NOT SET**` or `NOT SET (pending)` in the SHA column; the value must be `NOT SET` or a 40-hex SHA, optionally in backticks. Part B is not started.

## Evidence

Run output is kept untracked in the implementer worktree under `.tmp/proof/052-B/`.

| File | Command | Result | SHA-256 |
|---|---|---|---|
| `.tmp/proof/052-B/red.txt` | `uv run pytest tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py` (content of `3b3a580c3`, stub script) | exit 1: 19 failed; `test_seeded_drift_is_rejected` on its `returncode` assertion | `03648f84c2f6d7c74344a2f25c44354345e137fa17571e9ce8cb455ab8c57ffe` |
| `.tmp/proof/052-B/green.txt` | same command (content of `aa9e20de6`) | exit 0: 19 passed | `b01019473d8db3f0a03cb71e922049c69c527d2b3be1c61a74318084740bba46` |
| `.tmp/proof/052-B/check.txt` | `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | exit 0: `INACTIVE` | `0f3d0b9f38111459403b152e45d1533f04331addc1aa2cc0f9397d7d3fd9499f` |
| `.tmp/proof/052-B/generate.txt` | `... generate --root . --out .tmp/proof/052-B/gen` (committed tree `3b3a580c3`) | exit 0; 0 unparsable files; 42 forbidden edges in 21 files | `947cd683c52842d21e609e541d7859f787309b635cda23fcb8185936e3e2f31f` |
| `.tmp/proof/052-B/igx_gov.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `aa9e20de6`) | exit 0 | `265bcdf08ee2a64f3b777fe01ba5f3049c54e41c370b4f18da36b46b002de32d` |
