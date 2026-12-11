# AFS-W3G-07 identity allowlist for baseline JSON

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3G-07, I-5)

Branch `afs-w3g-07-baseline-allowlist`, base `8794fa531` (development).

## Decision (OD-AF-17, option A)

The row in [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](./ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) is proposed by this change. The deciding authority is the Operator, and the row has force only from the Operator merge. Before this change the register carried OD-AF-17 as `OPEN`; [`T-IGX-222-A`](../../../../governance/tickets/T-IGX-222-A.md) holds a transcription of an Operator decision D1=A of 2026-12-07.

## Allowlist entry (already on development)

PR #1086 (squash `25e64b221`) added the exact path `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` to `_EXECUTABLE_IDENTITY_ALLOWLIST_EXACT`. This change does not edit the verifier.

## Independent review (DP-60)

`T-IGX-222-A` records `Review: PASS @ 41c5a3bfd9bce34120aba7a4746894f95bc14a98`, reviewer session `local_2ef8efa0-5c17-470f-9748-ba78904f8b97`. `git diff 41c5a3bfd 25e64b221 -- scripts/qualification tests/qualification/ebh_7` is empty, and the verifier has no later change up to the base above.

## Behavioural test

`test_b5_post_pin_identity_accepts_only_the_allowlisted_baseline_file` runs `verify_executable_tree_identity` on a temporary git repository with one commit after the pin: the baseline file passes; a candidate baseline, a `.bak` sibling and `baseline.py` in the same folder are violations. `executable_identity_violations` (EBH-7 F10) loads the same `_path_allowed`.

- RED (test added after the entry was merged, so shown by removing the entry in the working tree): `uv run pytest tests/qualification/ebh_7/test_ebh_7_p03_b5_immutable_gates.py -q -k allowlist`: `2 failed, 4 passed`.
- GREEN (entry restored, verifier identical to the base): `uv run pytest tests/qualification/ebh_7/test_ebh_7_p03_b5_immutable_gates.py -q`: `10 passed, 2 failed`.

## Not claimed, still open

- `test_b5_executable_identity_test_vs_replay_head` and `test_b5_cli_all_pre_pytest_exit_zero` fail: the current tree differs from `EBH7_TEST_EXECUTION_SHA` in many paths outside the allowlist. This is the state before the new pin, not an effect of this change; PR #1086 recorded the same.
- No pin, ladder rung, FRZ row or qualification status is set or changed here.
