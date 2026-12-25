# Preparation read at the candidate head of repair package 2 (not a verdict)

Work package WP-L, family PRD (FRZ-PRD-01..12). Item AFS-W7-05-P166. This read counts for nothing until a verdict is stated at a pinned M3.

- Head read, S: `f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, PR 2317, not merged, not pinned).
- G2 in force: `f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- Last recorded result: verdict `WP_L_ROW_AUDIT_VERDICT_9D91C812.md`, stated at `9d91c8120c83b6de36e1d7f164f78e351ee97002`. No leg of this package was made at the G2 in force.
- Delta covered: `9d91c812..S`, that is `9d91c812..f8085e40` (held repair package: SEC-06 plugin provenance, CTR and RPL repairs, manifest tooling) and `f8085e40..S` (repair package 2). Both lists were taken from git.

## Point 2: rows rated WOULD FAIL

The table is empty: the last recorded verdict rated no WP-L row FAIL or NOT DETERMINABLE.

| Row | Fact | Still true at S | file:line | Closing action | Held path |
| --- | --- | --- | --- | --- | --- |
| (none) | | | | | |

## Point 3: rows against the delta

X-1 means the live sub-row excluded as in the verdict at `9d91c812`; this read says nothing on it.

| Row | Last result at 9d91c812 | Result at S | Places read | Reason | To confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| PRD-01 | excluded (X-1, whole row) | excluded | checklist scoping lines | untouched: live-scoped row | nothing |
| PRD-02 | excluded (X-1, whole row) | excluded | checklist scoping lines | untouched: live-scoped row | nothing |
| PRD-03 | A PASS; B X-1 | WOULD PASS at this tree | `integration_wiring.py`, `environment_wiring.py`, `redis_kv_store.py`, `kv_store.py`, `web_search_resolution.py` | Touched. Unstated plugin posture now requires provenance. KV mechanism members are renamed but typed, constructed in code; no string parser of the old value found. Web search default resolution keeps the previous skip-if-unbuildable behaviour. | runs: prod_q, PRD-03 nodes of the verdict, ci full |
| PRD-04 | A PASS; B X-1 | WOULD PASS at this tree | `environment_wiring.py`, `harness_host_runtime.py`, GCA strict factory injection, `production_capacity_wiring.py` | Touched. Startup composition passes the provenance policy through (stricter); capacity wiring change is a rename. | runs: prod_q startup nodes, memory gate, LKW tests with the `llm-ollama` extra |
| PRD-05 | PASS | WOULD PASS at this tree | `connected_source_host_wiring.py`, capacity `scheduler.py` | Touched. Changes pass provenance through, reformat or rename; no changed hosting, lifecycle or cleanup path. | runs: PRD-05 nodes, LKW tests |
| PRD-06 | PASS | untouched | diff of `intergrax/hosting`, `tests/unit/hosting` (empty) | untouched: health and readiness code and nodes unchanged | run: health readiness nodes |
| PRD-07 | PASS | WOULD PASS at this tree | lab `fastapi_router.py` change list | Touched only by admission tightening and a parser mode rename in lab health; strict serving path unchanged. | runs: serving classification and p2c nodes, prod_q |
| PRD-08 | A PASS; B X-1 | WOULD PASS at this tree | `environment_wiring.py`, `application_decision_composition.py`, `integration_wiring.py` | Touched. The posture-conditioned argument (`wiring_fails_closed`) adds a control in the failing-closed posture; no new production branch that skips one was seen in the lines read. | runs: rw_gates PRD-08 nodes, production composition gate |
| PRD-09 | PASS | WOULD PASS at this tree | health path diff, lab router | Health classification unchanged; startup composition changed around it. | runs: PRD-09 nodes |
| PRD-10 | PASS | WOULD PASS at this tree | changed path names (no Kafka, ASGI middleware, queueing, resilience or drain path) | Only the composition exercised by the strict serving wiring node changed. | runs: PRD-10 nodes, pb_s10 |
| PRD-11 | A PASS; B X-1 | WOULD PASS at this tree | `production_capacity_wiring.py:38,60,94`, `scaling_wiring.py`, `queue_depth.py`, capacity modules (rename-normalised diff) | Touched. Unqualified posture still builds no adapters; both cited nodes exist (`test_fc2_capacity_fail_closed.py:94,106`, file changed). Queue depth now states the provider it previously defaulted to. Action names, resource scopes and policy rule ids are renamed. | runs: PRD-11 nodes and the capacity test directory |
| PRD-12 | A PASS; B X-1 | untouched | `PROD_Q_FRZ_PRD_12_RECOVERY_PROCEDURE.md` and the files it cites (diff empty) | untouched: procedure and cited files unchanged; redrive changes are not cited by its rows | runs: the nodes it cites, prod_q |

Rows expected to be disturbed to a failure: none. Every row above except PRD-01 and PRD-02 needs its runs at M3; a missing run is not a failure here.

Document edits listed as owed by the verdict (checklist rows FRZ-PRD-07 and FRZ-PRD-08) are still owed: the checklist has no change in `9d91c812..S`.

## Fingerprint pins

No path or digest pin naming a changed file was found in the PRD row gate files searched (`tests/qualification/prod_q`, the PRD red-first probes, rw_gates, the production composition gate). Replay-X and EBH-7 counters are not inputs of a PRD row. Generated manifests, the manifest README, the held-path freeze file and the ladder were not counted.

## Limits

- No test was run. CI at S was not read or awaited.
- The delta was read by file list and by targeted diffs of the composition, capacity, KV, web search and redrive import changes, not line by line over all changed files; observability, document parser, loader, redrive and provider factory changes were judged mainly from their paths.
- The capacity comparison normalised the renamed backend names, which would hide a change that consists only of those words.
- The known-facts list was read as written. Its facts 1 to 3 (capacity queue metrics endpoint, backend binding, probe ids, adapter renames) sit in PRD-11 modules and change no refusal seen above; they concern backend naming, which this package's rows do not rate.
- The integrator note states that merged document text was not read, `roadmap_replay_x` and `ebh_7` pins were not run and CI was not awaited; none of these is an input of a PRD row read here.
