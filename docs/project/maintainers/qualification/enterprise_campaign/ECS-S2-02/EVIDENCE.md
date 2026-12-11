# ECS-S2-02 Inventory drift reconciliation - evidence record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (task ECS-S2-02; requirement R12).

Measured revision: `38e9470039f09c5166c9295fc9fa484c6537fe5a` (`origin/development`).

## Result

The stale row is already removed on `origin/development`. This task changes no inventory, test, fixture or pin; it adds this record only.

The acceptance criterion "the repin-delta test passes" is **not met** on the measured revision (6 failed, 19 passed). The failures come from later inventory drift, not from the R12 row. ECS-S2-02 is therefore not complete.

## Stale row

- Inventory: `tests/qualification/roadmap_replay_x/_w06_eqo_prod_delta.py`, `W06_EQO_PROD_DELTA_BATCHES`.
- Row: `"intergrax/runtime/__init__.py",`.
- Removed by `179e25822ed58af7b4e8091dd007611ec8214304` (EC04-DELTA-02 Package C), an ancestor of the measured revision.
- `git show 179e25822 -- <inventory>` shows one deleted line and no other change in that file.
- The inventory blob is `d4031d0a1042fdc8ad90e307ca1131b7e3317cab` both at `179e25822` and at the measured revision, so no record changed since the removal.
- `git grep "intergrax/runtime/__init__" origin/development -- tests scripts` returns no match.

## Blob identity of `intergrax/runtime/__init__.py`

All blobs are `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391` (empty tracked file).

| Revision | Meaning |
|---|---|
| `a7d83925b375b5f08eb0f175ced2c17fa026bba9` | DUP-X pin |
| `179e25822^` | before the removal |
| `179e25822` | after the removal |
| `38e9470039f09c5166c9295fc9fa484c6537fe5a` | measured revision |

## DUP-X pin

The pin value `a7d83925b375b5f08eb0f175ced2c17fa026bba9` is the same at `179e25822^` and at the measured revision (`_replay_constants.py`, `_prod_delta_disposition.py`, `_vbn_replay_counter.py` in `roadmap_replay_x/`; `ebh_7/_ebh7_f10_canonical_inputs.py`). This task does not change it.

## Repin-delta test

Command: `uv run pytest tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py -q --junitxml=<scratch>`; exit code 1; 6 failed, 19 passed.

Failing tests:

- `test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone`
- `test_the_legacy_projected_pin_matches_the_reconciliation_closure`
- `test_the_remainder_fingerprint_is_recomputed_from_the_current_inventory`
- `test_the_current_head_inventory_gate_is_green_at_the_repinned_counters`
- `test_hidden_removal_of_an_added_candidate_fails_the_inventory_gate`
- `test_a_balanced_substitution_of_an_added_candidate_fails_with_a_fingerprint_violation`

Measured drift against the pins:

- Raw candidates 7566 against 7565; semantic surfaces 2081 against 2080; legacy projected 1984 against 1983; remainder raw count 7565 against 7564.
- Remainder fingerprint `84827818dac7e5f483d1aabc24c50fe2c33fee53ddacf1d5485fbf3be8ec6f8e` against pinned `72804e1cfedafd3f35aa54d37394dc4a4aef869450dd419c00a6d888ce8868b2`.
- 12 recorded exclusion ids are absent at their recorded line; the same module and member exist at other lines, in `post_run_governance_binding.py`, `postgresql_task_checkpoint_store.py`, `scheduler.py`, `store.py`, `tool_loop.py` and `tool_planning_service.py`.

The test file and the inventory are unchanged by this task, so the failures exist on the measured revision itself. Clearing them needs a repin of counters, fingerprint and fixture ids with attribution of the added candidate. R12 keeps other records and assertions unchanged, so that repin is outside this task. `ECS-S3-08/ECS-S3-08_NONE_JUSTIFICATIONS.md` already records this file as red on an earlier revision.

## Acceptance

| Criterion | State |
|---|---|
| Inventory diff removes exactly the one stale row | Met (`179e25822`) |
| Blob digests are identical | Met |
| Repin-delta test passes | Not met (6 failed, 19 passed) |
| DUP-X pin unchanged | Met |
