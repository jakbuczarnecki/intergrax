# ECS-S2-01 RP3 - independent verdict

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S2-01, R10, acceptance C-GATE, invariant I-3, rule Q6).

## Subject

- PR 1732, branch `ecs-s2-01-rp3`, head `c9de5d501186da9249772f7fd074e6beb02eb694`: COMPAT-X re-pin 3 and the REPLAY-X production-delta rows (record `REPIN_3.md`).
- Base of the delta: `d0f2a205eba21aa52e36baac7816b1afe5bf15bc`.
- Verifier: item ECS-S2-01-RP2-V, a different session from the producer. Nothing was corrected; the only file written is this one.

## Method

Fresh-process inventory (`python -I`) on a `git archive` of d0f2a205e and on this head; candidate-id set difference; line-level comparison of the nine moved ids; full read of the product diff d0f2a205e..HEAD over `intergrax`, `agents`, `applications` (49 files); per-path ledger check by script (latest commit in range per path, ancestor test against the row head, blob comparison where the row head is a squashed PR branch tip); per-row text and witness reading; two seeded negatives; test runs.

## Commands and exit codes

| # | Command (abridged) | Exit | Result |
| --- | --- | --- | --- |
| 1 | fresh process, inventory at d0f2a205e archive | 0 | raw 7585, remainder 7584, surfaces 2086, legacy 1989, exclusions 5499, shim 512, unclassified 0, fingerprint 7d517b61... |
| 2 | fresh process, inventory at this head | 0 | identical to 1 in every count, every kind and the fingerprint |
| 3 | candidate-id diff of 1 and 2 | 0 | 9 removed, 9 added, all `wire.*` exclusion ids; surface ids identical |
| 4 | fresh process, import `security_audit_trail`, then inventory | 0 | 7586 (event.payload 39 to 40) |
| 5 | pytest `test_compat_x_pdc_x_p7_repin_delta.py` with 3 unit files and `test_ec03_prod_delta_disposition.py` in one process | 1 | 5 failed, 76 passed, `assert 7586 == 7585` |
| 6 | negative (a), shim-path module seeded in `intergrax/runtime/`, pdc_x_p7 file, `-x` | 1 | red: `1991 == 1989` (legacy-projected pin); inventory 7587 raw |
| 7 | negative (b), row for `hosting/foreground.py` removed, 2 replay files | 1 | 3 failed (`test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero`) |
| 8 | `git checkout HEAD -- <file>` after each, `git status --porcelain` | 0 | empty output (clean tree) |
| 9 | `roadmap_replay_x` 6 files, one run, bounded (`ecs-s2-01-rp2-v3`) | 0 | 82 passed in 46 s |
| 10 | witnesses: GCA trust admission, fail-open set, capacity tenant, planner events, impact map | 0 | passed (with the next line) |
| 11 | `test_host_binding_mig7.py` plain | 1 | 3 failed: `qdrant_client` not installed (environment, not a defect of the PR) |
| 12 | `test_host_binding_mig7.py` with `--extra vector-qdrant --extra llm-ollama` | 0 | 7 passed |
| 13 | `tests/qualification/compat_x/test_*.py` (21 files), one run, bounded (`ecs-s2-01-rp2-v2`) | 0 | 368 passed in 2644 s (44 min), no failure; task state success, ended 2026-12-12T20:16:15Z |

An earlier bounded run with `-p no:cacheprovider` ended exit 4 (usage error, `cache_dir` unknown option) after 87 s and is not counted.

## Results per check

### 1. Inventory: PASS

- The pins reproduce exactly in a fresh process, both at d0f2a205e and at this head. The classifier files differ between the two trees only in the pin constants (no removed or edited classification logic).
- Delta: nine candidate ids left and nine entered, all `wire.*` exclusions. I compared the source lines: they are the same constructs at a new line. `strict_serving_package_trust.py` `model_validate_json` 59 to 93; `online_evaluation_registry.py` `model_dump` 95 to 99, `model_validate` 97 to 101, `model_validate_json` 305 to 303, `model_dump_json` 309 to 307; `capacity/events.py` `model_dump` 56 to 108, 76 to 124, 158 to 190; `retry_engine.py` `model_validate` 191 to 205. Surfaces, shim paths and kinds did not change.

### 2. Merits: PASS with observations

I read the whole product diff (49 files, 1024 insertions, 393 deletions). I found no compat alias, shim module or new version constant that the inventory misses as such. Things the inventory cannot see (all observations, none blocks):

- `OnlineEvaluationObservationUnavailableError(OnlineEvaluationTenantBoundaryError, KeyError)` keeps both old catch contracts: a deliberate compatibility bridge, named in the row text.
- `integrations/registry/circuit_breakers.py` re-exports `create_integration_circuit_breaker`, which moved to `_shared/circuit_breaker.py`: a re-export alias of a moved symbol, labelled as a sanctioned composition surface and still used by `vector_store_circuit_breaker.py`.
- The operator trust file gained a required top-level key `publisher_keys`. The file format has no version; old files are refused (fail-closed).
- Capacity event payloads (unregistered, unversioned): `capacity_signal_collected` gains `signal_id`; run and task ids come from the identity authority; the `tenant_id="harness"` default and the `run_id` parameters were removed.
- `reassert_stored_attestation` does not refuse an installation that stores no attestation material (residual RES-AB-5, documented).
- `ModelCallRuntimeEvidenceAdapter._canonical_tool_definitions` duplicates the nexus materializer logic.
- `planner_events.record_plan_failed` changed signature without an alias; `git grep` shows no in-tree caller, so no break.

### 3. Registry dependency: DEFECT, reproduced (finding F1)

- The inventory reads process-global registry state. `_registry_event_candidates` calls `list_registered_payload_schema_ids()`, whose default includes extension schemas. `security_audit_trail.py:270` registers `SecurityAuditPayloadV1` (`security.audit_entry.v1`, `extension=True`) at import time. Any process that imports it before the first `build_closed_world_report()` call (the report is `lru_cache`d, so the first call wins) sees 7586, not 7585.
- Reproduced: fresh process 7585; after importing that one module 7586; in pytest, collecting the pollution files before `test_compat_x_pdc_x_p7_repin_delta.py` gives 5 failures on `7586 == 7585`. (The record says 6; I count 5. Both agree on the cause.)
- Five extension schemas exist in the tree (registered by `register_decision_lifecycle_domain_signals`, `register_decision_verification_domain_signals`, `register_application_execution_stage_domain_signals`, `register_token_optimization_domain_signal` and `security_audit_trail`; a dynamic route also exists in `extension_sdk.py:132`). The registry grows from 39 to 44 event payload ids once they are registered. In the fresh process the AST scan does not see them either, so these five versioned surfaces are in neither the pin nor the inventory.
- Judgement: this is a gate defect against C-GATE ("deterministic, fail-closed"). The same tree gives 7585 or 7586 or more depending on collection order. It gives a false red when a polluter is collected first, and the fresh-process pin means real new extension schemas are not detected at all (they are never in the pin), so it can hide a real new surface of that kind. It does not hide the nine moved ids or any surface counted in the pin.
- Exposure: `tests/qualification/compat_x` is in no CI shard (`.github/workflows/unit-tests.yml` runs `tests/unit`; the only `roadmap_replay_x` use in CI is `test_replay_x_closure_counters_computed` alone). No file outside `compat_x` imports the builder. So CI is not exposed today; the full compat-x run and any ad-hoc combined run are. The 21-file compat-x set is green only because no module of it registers an extension schema before the first inventory call.
- Smallest fix: in `tests/qualification/compat_x/_compat_x_closed_world.py`, `_registry_event_candidates` should call `list_registered_payload_schema_ids(include_extensions=False)`. Verified in a scratch process: polluted, unpatched 7586; polluted, patched 7585; fresh pins unchanged. A complete fix also needs a deterministic discovery of the extension schemas (so that they are in the inventory). Both change a classifier source, which the specification (line 462) allows to differ only by AFS-W3G-09: a requirement change reserved for the Operator. The route without a requirement change is a defined registry state for the measurement plus a separate pinned gate for extension schemas (see the C-GATE line).
- Does it block acceptance? It does not invalidate the re-pin numbers (they are right for a fresh process, which is how the gate is run). It does block the claim that the gate is deterministic.

### 4. Ledger: PASS with findings F2, F3

- 25 rows (19 at head `5da1f1462`, 6 for #1725 at head `cee8531e6`), read in full against the cited PR diffs. The text of each matches the diff (spot-checked in detail: #1698 `package_wiring.py` and `roster_agent_contract_authority.py` row text matches the commit `37b75c6f4` hunks exactly; `online_evaluation_registry.py`; impact map; the six #1725 LKW paths; the env example comment-only row).
- Witnesses: every cited witness file exists and exercises the path; `test_host_binding_mig7.py` needs the qdrant and ollama extras (check 11 and 12), the others ran green.
- Coverage: 49 product paths changed between d0f2a205e and the head. For each, a row exists whose head contains the latest change to the path, with four apparent exceptions that I resolved by hand: three `ECS-S5-13-RES` paths (`revision_trust_admission.py`, `strict_production_serving_launcher.py`, `strict_serving_package_trust.py`) whose row head `8f755c60a` is the PR branch tip, not an ancestor of the squash commit; the blobs at `8f755c60a` and at HEAD are identical, so covered. `business_outcome_webhook_verifier.py`: net change since d0f2a205e is the `Mapping` import only (a later commit reverted the first commit's `compare_digest` edit), which the row says. For paths marked "existing row covers the latest change" the older row texts fit (capacity files, `scaling_wiring.py`, `queue_active_work.py`, `in_flight_adapter.py`, `circuit_breaker.py`, `catalog.py`, `register.py`, `planner_events.py`, `hook_runtime_guard.py`, the evidence adapter, `canonical_tool_dispatch.py`, the LKW model-runtime proof).
- Finding F3: the record's path table does not list `package_wiring.py` and `roster_agent_contract_authority.py`, although rows exist for them (documentation gap only).

### 5. Negatives and weakening: PASS

- Diff of `tests/qualification/compat_x`, `_prod_delta_disposition.py` and the closure counter test between d0f2a205e and the head: the only removed lines are the old pin constants (7582 and 7583 pins and the old measured-at SHA). No assertion, gate, tolerance or negative control was deleted or loosened. Added: the F1 classifier row and its test (from #1714, part of the range, not of this PR).
- Negative (a): a module `intergrax/runtime/legacy_compat_shim.py` (path matches `legacy_`) is discovered (raw 7585 to 7587, shim 512 to 513) and turns `test_the_legacy_projected_pin_matches_the_reconciliation_closure` red. My first seed in `intergrax/zz_seed/` was outside the fixed discovery roots and was correctly not seen; it is not counted.
- Negative (b): removing the sole row of `hosting/foreground.py` turns three mechanical exit gates red. Note that `test_ec03_prod_delta_disposition.py` alone stays green in that case (it does not run the real-repo unscoped-path check); the real check lives in the mechanical exit gates and the closure counters.
- Both seeds were removed with `git checkout HEAD -- <file>` / `rm` of the untracked file; `git status --porcelain` is empty.
- Finding F2: the ledger gate checks that a path has some row with an allowed head, not that the row's head contains the path's latest change. A later change to a path that already has any row stays green. I verified this by hand for all 49 paths. Not a weakening by this PR; a gap in the gate that I recommend closing.

### 6. Runs

See the table. The compat-x run was executed on a tree that, during part of the run, held the seeded negative (a) file (about two minutes) and was run after `uv run --extra` installed extra packages for the witness check. The inventory report is cached per process; a seed visible during the first call would have shown as a pin failure, row 13 shows no failure, so the seed did not reach the cached report. All runs used exactly revision `c9de5d501186da9249772f7fd074e6beb02eb694` (clean tree apart from this file).

### Limit of this verdict (revision coverage)

The verdict binds to `c9de5d501186da9249772f7fd074e6beb02eb694` only. `development` has since received PR 1734 and PR 1739 (product changes) and PR 1730 (`spine_payload_codec.py`, no replay-x row). Those are not covered here; they are the scope of item ECS-S2-01-RP4. This is a limit of the verdict, not a failure of PR 1732.

## Findings

1. F1, major: the COMPAT-X closed-world inventory depends on process-global registry state (extension payload schemas); pins hold only for a fresh process; five real extension schemas are in no inventory. File: `tests/qualification/compat_x/_compat_x_closed_world.py`, `_registry_event_candidates`. Needed: `include_extensions=False` plus a deterministic discovery of extension schemas; Operator decision (requirement change, specification line 462), or the route without one: a defined registry state for the measurement plus a separate pinned gate for extension schemas.
2. F2, minor: the ledger gate does not bind a row head to the latest commit of its path (`tests/qualification/roadmap_replay_x/_prod_delta_disposition.py`, `scoped_prod_delta_disposition_violations`). Needed: check that the row head contains the latest commit of the path.
3. F3, minor: `REPIN_3.md` path table omits the two #1698 rows (`package_wiring.py`, `roster_agent_contract_authority.py`) and states 6 failures where I reproduce 5.
4. F4, observation: the product changes carry a dual-base exception, a re-export alias, an unversioned trust-file key, capacity payload changes and a documented RES-AB-5 leniency, none visible to the inventory (check 2).
5. F5, process: no goal was open for this item in my session, so `igx_goal test-claim` and `test-record` failed with a bad goal id; the runs were made without a claim.

## Not verified

- CI behaviour on a real runner; the unit-test shards.
- The full content of every witness test beyond reading its assertions for the changed path; witnesses other than the listed ones were not executed.
- The ECS-S5-31 and ECS-S5-30 files in the range (the PR 1728 subject), the other 18 campaign surfaces, the `COMPAT_EXACT_DELTA.json` content beyond the pins.
- The semantics of the product changes beyond reading the diff (no behavioural test run of the full unit suites).
- That PR 1732 is merged; this verdict is bound to the head SHA above.

## Verdict

ACCEPTED WITH FINDINGS. The re-pin numbers, the nine line moves, the 25 ledger rows and the 49-path coverage are correct at the stated head, no gate was weakened, both negatives turn red, and the 21 compat-x files and the 6 replay-x files pass. F1 is a real defect of the gate and is not softened: see the C-GATE line.

C-GATE (ECS-S2-01 acceptance): DOES NOT HOLD as written. C-GATE requires a deterministic gate; the closed-world count depends on the process-global payload registry (F1), so the same tree gives 7585 or 7586 by collection order, and five real extension schemas are never inventoried. This blocks ECS-S2-01 acceptance until corrected. Required correction: in `tests/qualification/compat_x/_compat_x_closed_world.py`, `_registry_event_candidates` calls `list_registered_payload_schema_ids(include_extensions=False)` (pins unchanged), plus a deterministic discovery of extension payload schemas with its pin and a negative test (a registered extension schema must change the count; import order must not). Correction of wording: this option changes `_compat_x_closed_world.py`, and the acceptance text (specification line 462) allows that file to differ only by the AFS-W3G-09 change. So the option is a requirement change reserved for the Operator, not an owner decision. The route that needs no requirement change is determinism outside the classifier sources: a defined registry state for the measurement (the measurement runs from a known, fixed registry state instead of whatever the process holds) plus a separate pinned gate for extension schemas. The correction is outside this verifier's scope and is not part of the re-pin figures of PR 1732.
