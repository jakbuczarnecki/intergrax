# AHS-XP-07 stage approval record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (task AHS-XP-07).

## Delivery

- PR #1796, merge commit `a473a6c8751d86002409e79115c85633c6d8c253`.
- `intergrax/runtime/governance/sqlite_stage_approval_store.py`: `SQLiteStageApprovalStore`, a durable SQLite implementation of the Governance stage approval store port.
- `intergrax/runtime/governance/contracts/stage_approval.py`: the contract (scope, stage, approval, refusal reasons).

## Independent verification

Done by the read-only reviewer on 2026-12-13 against development `fd66b447c1dc546000083753293bdeb7198e43ae`. Verdict: PASS. Line numbers refer to `sqlite_stage_approval_store.py` at that SHA.

| Criterion | Code | Test (`tests/unit/runtime/governance/test_sqlite_stage_approval_store.py`) |
| --- | --- | --- |
| An approval survives a restart | records are rows in an on-disk file; each call opens a connection with `synchronous=FULL` (lines 59-64); `:memory:` and `file:` paths are rejected (lines 44-47) | `test_approval_survives_restart`, `test_in_memory_path_rejected` |
| Retrieval is limited to the exact scope | `verify` and `revoke` compare the stored scope to the requested one (lines 145-146, 157-158) | `test_retrievable_only_within_scope` |
| A shadow approval does not authorize another stage | the stage is part of the scope compared above | `test_shadow_approval_does_not_authorize_other_stage`, `test_separate_approvals_per_stage` |
| Expired references are refused | `verify` refuses at `now >= expires_at` (lines 149-150) | `test_expired_reference_refused_after_restart` |
| Forged references are refused | a reference without a stored digest is `UNKNOWN_REFERENCE` (lines 141-143) | `test_forged_reference_without_record_fails_closed`, `test_reference_on_empty_store_fails_closed` |
| Revoked references are refused | the `revoked` flag is persisted and checked (lines 147-148, 159-163) | `test_revocation_is_durable` |
| Only a hash of the reference is stored | the key is a SHA-256 digest (lines 39-40, 96); the clear reference is only returned to the caller | `test_reference_not_stored_in_clear` |
| Self-approval is refused | `grant` raises when approver equals requester (lines 77-78); timeout is bounded (lines 79-81) | `test_self_approval_and_bad_timeout_refused` |

Targeted tests on that head: 191 passed, including `tests/unit/runtime/governance/test_sqlite_stage_approval_store.py`.

## Owner acceptance

The Operator, acting as Governance owner, accepted XP-07 on 2026-12-13, on condition of independent verification. That condition is met (section above).

Decision (English rendering, not a verbatim quote): "approve the owner acceptances for the delivered solutions, provided that independent verification confirms all applicable acceptance criteria, taking later changes on development into account; record each acceptance with the exact SHA."

Accepted at SHA `fd66b447c1dc546000083753293bdeb7198e43ae`; the code was delivered at `a473a6c8751d86002409e79115c85633c6d8c253`. Acceptance covers the store, its contract and the tests above. No qualification status is claimed here.

## Residual limits and findings

- LOW: a forward-dated `now` passed to `grant` (`sqlite_stage_approval_store.py`, line 82) can push `expires_at` beyond `MAX_APPROVAL_TIMEOUT` relative to real time.
- The approver identity is an unauthenticated string.
- Nothing consumes the store yet.

## Out of scope

The link between the store and the promotion path belongs to AHS-W6-01.
