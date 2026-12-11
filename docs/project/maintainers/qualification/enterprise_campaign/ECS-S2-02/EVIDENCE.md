# ECS-S2-02 Inventory drift reconciliation - evidence record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (task ECS-S2-02; requirement R12).

Measured revision: `1de775f89` (`origin/development`) with the ECS-S2-01 re-pin.

## Result

The stale row was already removed on `development`. The one acceptance criterion that failed at the first measurement (`38e947003`: 6 failed, 19 passed) is met after the separate re-pin recorded in `../ECS-S2-01/COMPAT_EXACT_DELTA.json` (`inventory_repin`), approved by Operator decision 2026-12-11. The R12 task itself changes no inventory, test, fixture or pin; its acceptance wording needs no amendment.

## Stale row

- Inventory: `tests/qualification/roadmap_replay_x/_w06_eqo_prod_delta.py`, `W06_EQO_PROD_DELTA_BATCHES`.
- Row: `"intergrax/runtime/__init__.py",`.
- Removed by `179e25822ed58af7b4e8091dd007611ec8214304` (EC04-DELTA-02 Package C), an ancestor of the measured revision.
- `git show 179e25822 -- <inventory>` shows one deleted line and no other change in that file.
- The inventory blob is `d4031d0a1042fdc8ad90e307ca1131b7e3317cab` both at `179e25822` and at the measured revision, so no record changed since the removal.
- A search for `intergrax/runtime/__init__` in `tests` and `scripts` returns no match.

## Blob identity of `intergrax/runtime/__init__.py`

All blobs are `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391` (empty tracked file).

| Revision | Meaning |
|---|---|
| `a7d83925b375b5f08eb0f175ced2c17fa026bba9` | DUP-X pin |
| `179e25822^` | before the removal |
| `179e25822` | after the removal |
| `889c64e6e` | measured revision |

## DUP-X pin

The pin value `a7d83925b375b5f08eb0f175ced2c17fa026bba9` is the same at `179e25822^` and at the measured revision (`_replay_constants.py`, `_prod_delta_disposition.py`, `_vbn_replay_counter.py` in `roadmap_replay_x/`; `ebh_7/_ebh7_f10_canonical_inputs.py`). Neither this task nor the re-pin changes it.

## Repin-delta test

Command: `uv run pytest tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py` (run with the negative-control file, see `../ECS-S2-01/EVIDENCE.md`).

Result on the re-pinned tree: all 25 tests of the file pass (exit code 0; 122 passed in the five-file run on `1de775f89`, 0 failed).

## Acceptance

| Criterion | State |
|---|---|
| Inventory diff removes exactly the one stale row | Met (`179e25822`) |
| Blob digests are identical | Met |
| Repin-delta test passes | Met (25 passed) |
| DUP-X pin unchanged | Met |
