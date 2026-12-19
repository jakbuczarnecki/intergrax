# PLAN T-IGX-065-A (PT-T01)

**Status:** the files of section 2 are already tracked on `development`; nothing here approves the commits that landed them. Signature and lifecycle state are recorded in the ticket, not in this file.

**Matrix SSOT:** `tests/unit/campaign_b/_pt_t01_matrix.py`.

**Tier statement:** tests only (`tests/unit/campaign_b/`). No change in Tier-0 / Tier-1 `intergrax/`, Tier-2 `agents/` or Tier-3 `applications/`, and no new import edge between tiers.

## 1. Scope

Keep the Campaign B PT-T01 matrix (18 rows, NT-01..NT-16) as the tracked inventory of negative probes: every row has one disposition, every `ACTIVE` row has existing pytest targets, and those targets pass. PT-T01 is a probe: it executes negatives owned by other tickets and repairs none of them.

## 2. Write set (exact)

| Path | Intent |
|---|---|
| `tests/unit/campaign_b/_pt_t01_matrix.py` | Matrix rows, tracked target list, A4-006 target, embedded self-tests |
| `tests/unit/campaign_b/test_pt_t01_matrix_registry.py` | Registry guards over the matrix |
| `tests/unit/campaign_b/test_pt_t01_nt02_posture_contract.py` | NT-02 (A4-015) posture contract |
| `tests/unit/campaign_b/test_pt_t01_tracked_negatives.py` | Executor of every tracked target in a child pytest process |

## 3. Dispositions

18 rows: 14 `ACTIVE`, 3 `HELD_OUT`, 1 `CONDITIONAL`. The tracked list is the targets of the `ACTIVE` rows plus the A4-006 target `tests/unit/scripts/test_check_runtime_event_tenant_propagation.py`.

| Row | Finding | Disposition | Reason | Owner |
|---|---|---|---|---|
| NT-04b | A4-026 | `HELD_OUT` | detector scope | T-IGX-051-J |
| NT-07 | A2-049 | `HELD_OUT` | trace classifier | T-IGX-051-J |
| NT-15e | X-ESC-E5 | `HELD_OUT` | ERL tenant | `PT-WF-follow-on` (no ticket recorded in the matrix) |
| NT-08 | A6-007 | `CONDITIONAL` (not executed here) | PT-WD owns | T-IGX-043-I |

Reconciliation owners: the matrix names T-IGX-051-J for NT-04b and NT-07, but no ticket file for it exists on the tree, so their reconciliation is unowned until a ticket is allocated; the NT-15 implementation (`ACTIVE`, probed here) is owned by PT-WF, ticket T-IGX-043-J. PT-T01 closes none of these.

## 4. FRZ rows

None claimed. The FRZ-TEN-02 / FRZ-TEN-07 rows listed for node PT-T01 belong to T-IGX-078-D, and `RW_PLAN.md` records that T-IGX-065-A is not a train ticket (owner AF-CLOSE under D-2). A green run of this plan is not FRZ, G2 or G6 evidence.

## 5. Known red node and its repair

`tests/unit/campaign_b/test_pt_t01_nt02_posture_contract.py::test_nt02_strict_host_flag_prepares_production_mode` is **red** on the tracked tree (run of 2026-12-04 at `c20360ff14147dc21c18f27330036695b497295c`: 1 failed, 1 passed): a strict agent without host materialization raises `StrictExternalWorkHostAgentInjectionError` before the `production_mode` assertion. Repair, inside the write set and with no product change: replace that node with `test_nt02_strict_host_flag_requires_host_materialization`, which constructs the agent with `require_sanctioned_external_work_mutations=True` and no materialization binding and asserts that `build_context` raises `StrictExternalWorkHostAgentInjectionError` and that `RuntimeContext.build` is not called. The control `test_nt02_bare_external_contractor_agent_default_is_relaxed` is unchanged.

## 5A. Negative tests (red to green)

No historical red-first claim is made: the files are already landed. Each guard is shown to be red on a deliberate defect and green on the pin, which contains the repair of section 5. The defect is applied only in a detached worktree (per `/igx-worktree`) at the implementation pin and is never committed.

| Id | Defect applied | Red node(s) | Green |
|---|---|---|---|
| NT-PTT01-01 | Delete the `NT-04b` row from `PT_T01_MATRIX` | `test_pt_t01_matrix_registry.py::test_pt_t01_matrix_row_count_is_canonical`, `::test_pt_t01_matrix_identifier_set_matches_canonical_inventory` | tracked tree |
| NT-PTT01-02 | Replace the NT-01 target path with a non-existent file | `test_pt_t01_matrix_registry.py::test_pt_t01_mapped_source_files_exist`; `test_pt_t01_tracked_negatives.py::test_pt_t01_tracked_negative_probe_passes` for that target | tracked tree |
| NT-PTT01-03 | Drop `A4_006_TRACKED` from `ACTIVE_TRACKED_PYTEST_ARGS` (remove the `+ (A4_006_TRACKED,)` term) | `test_pt_t01_matrix_registry.py::test_a4_006_emitter_gate_listed` | tracked tree |
| NT-PTT01-04 | In `test_nt02_strict_host_flag_requires_host_materialization` construct the agent without `require_sanctioned_external_work_mutations=True` | that node (nothing is raised) | pin |

NT-PTT01-04 only shows that the refusal depends on the strict flag; the product behaviour is not changed. The control `test_nt02_bare_external_contractor_agent_default_is_relaxed` stays green. "Tracked tree" in the rows above means the unmodified pin.

## 6. Verification

The repository pytest plugin isolates cache and basetemp per invocation, so no cache or basetemp option is passed. On the implementation pin, one step each, within the test budget (no `-n`, one outer `uv run pytest` at a time):

1. `uv run --frozen pytest tests/unit/campaign_b/test_pt_t01_matrix_registry.py tests/unit/campaign_b/test_pt_t01_nt02_posture_contract.py`
2. `uv run --frozen pytest tests/unit/campaign_b/test_pt_t01_tracked_negatives.py` (runs one child pytest per tracked target, serially; run in the background)
3. `uv run --frozen ruff check tests/unit/campaign_b`
4. `uv run python -m scripts.governance.igx_gov ticket`

The red runs of section 5A use command 1 (NT-PTT01-01, -03, -04) or commands 1 and 2 (NT-PTT01-02).

A failing tracked target is reported to its owner ticket; it is not repaired, skipped or removed from the matrix under this plan.

## 7. Out of scope

Product code; the probe tests owned by other tickets; the targets of `HELD_OUT` and `CONDITIONAL` rows; changing any disposition (needs a plan amendment); `scripts/`, `.github/`, docs trees; FRZ promotion; closure of ARCH-FREEZE.

## 8. Landed history

The files of section 2 were landed by earlier commits, among them `4f0013067` (`test_pt_t01_matrix_registry.py`), `6fdc2b5c2` (`test_pt_t01_nt02_posture_contract.py`) and `381124521` / `e5ad56142` (`test_pt_t01_tracked_negatives.py`). Signing this digest does not retroactively authorize or review them.

## Plan digest

Computed with `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-065-A.md`. The value is recorded outside this file, because a plan cannot contain its own digest.
