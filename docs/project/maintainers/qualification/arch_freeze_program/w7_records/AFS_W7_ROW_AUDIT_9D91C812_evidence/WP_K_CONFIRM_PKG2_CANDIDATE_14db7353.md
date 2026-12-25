# Confirmation of the second repair set at the candidate head (not a verdict)

Item: AFS-W7-05-P185. Work package WP-K (OBS, REG). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

## 1. Head and status

- Candidate = `14db7353cbb8aa74cf25cd76210d3f368e660809` (head of `afs-final-repair-package-2`, pull request 2317; not merged, not pinned). Delta read from git: `f8aae0177bdcdbaa61a29ed19fac6b20faf94548..14db7353`, second and third repair sets.
- This read counts for nothing until a verdict is given at a pinned M3 candidate. It changes no row status and no register.
- One more unit will follow (manifest drift script and its unit test). It is not covered here.

## 2. Facts named at S as failing a row

| Row | Fact | Still true at the candidate | File and line |
|---|---|---|---|
| none | No fact was rated WOULD FAIL at S | - | - |

For reference, the two FRZ-REG-06 facts of the read at S: F1 (two outcomes, observed only at `9d91c812` on the earlier helper) has no new observation here; F2 (connections never closed, no `OperationalError` handling seen, `intergrax/runtime/external_operations/sqlite_tool_life_durable_stores.py:69-71`) is still true. Neither file is in the delta.

## 3. All rows

| Row | Result at S | Result at the candidate | Places read | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-OBS-01..07 | untouched (PASS at 9d91c812) | untouched by S..candidate: result at S stands | changed path list; product diff searched for emit, publish, task, run, trace, correlation and tenant lines (none) | No events, observability runtime, diagnostics or attestation path changed. The log search contract (`integrations/contracts/observability_backend.py`, two providers, the log tools) is a read query on an external backend | named nodes of the earlier verdict pass |
| FRZ-REG-01, 02, 03 | untouched (PASS at 9d91c812) | untouched by S..candidate: result at S stands | `tests/qualification/qual_x` references against the path list | No rollup or negative control file changed | rollup, nodes and negative controls pass |
| FRZ-REG-04 | NOT DETERMINABLE (O) | NOT DETERMINABLE (O) | allowlist inventory against the path list | No allowlist line added or removed under `scripts/` or `tests/`; the scope question is unanswered | Operator answer; reg04 nodes pass |
| FRZ-REG-05 | NOT DETERMINABLE (E) | NOT DETERMINABLE (E) | s5_27 test run (below); search for names removed by the delta | The s5_27 builder and record nodes pass at the candidate, so the fact behind the earlier red nodes is absent. The renamed web search test file and removed symbols have no stale reference in `tests`, `testing_support`, `scripts`, `governance` or product code (the only hits are negative assertions in `test_provider_selection.py`). The other inventory runs are not done | compat_x, config_x, state_x, P3 and s5_27 green at M3 |
| FRZ-REG-06 | WOULD PASS, conditional (E) | untouched by S..candidate: result at S stands | store and L3-R8 helper against the path list; new test files searched for random, sleep and clock calls (none) | Neither the store nor the helper changed | the node in M3 runs, one outcome, no new occurrence |
| FRZ-REG-07 | NOT DETERMINABLE (E) | NOT DETERMINABLE (E) | changed `test_*.py` count | 284 changed `test_*.py` files since `026479a835` at the candidate (283 at S) | clean-checkout delta run at M3 with manifest, reds classified |
| FRZ-REG-08 | untouched (PASS, architecture part) | untouched by S..candidate: result at S stands | path list | No classification gate changed | P4 nodes pass |
| FRZ-REG-09 | NOT DETERMINABLE (O) | NOT DETERMINABLE (O) | path list | Operator answer: none | Operator answer |
| FRZ-REG-10 | WOULD PASS | WOULD PASS | `test_ebh_2a_public_contract_boundary_gate.py` (named by `_p5_freeze_selection_catalog.py`), run below | The only referenced file the delta changes; it passes | P5 assembly file passes |

## 4. Runs

In a detached worktree at the candidate: `python -m pytest -q tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py`: 96 passed, exit 0. A first attempt with `-p no:cacheprovider` ran no test (exit 4, unknown option `cache_dir`).

The read at S did not name one fact: the dispatched `full` profile at S failed on the getattr gate (run 51717038298, `test_ebh_2a_public_contract_boundary_gate.py:390`). The delta replaces that call: `python scripts/maintenance/check_harness_no_getattr.py` (full scan) at the candidate reports OK, exit 0.

## 5. Limits

- Not a verdict. Generated manifests, the manifest README, the held-path freeze file, the ladder and the fingerprint pins under `tests/qualification` are not counted.
- "Untouched" rests on git path lists and text searches; the changed documents and provider code were not reviewed line by line for claims outside my rows.
- No `ci full` result at the candidate is used here.
