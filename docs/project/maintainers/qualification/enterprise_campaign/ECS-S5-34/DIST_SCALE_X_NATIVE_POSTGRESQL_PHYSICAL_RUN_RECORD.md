# ECS-S5-34: DIST-SCALE-X PostgreSQL-only physical runs on native PostgreSQL 17 (2026-12-12)

This record changes no disposition, requirement or qualification status. It grants no `PASS` for any workload of the locked profile. Historical manifests are untouched.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Answers part of `INDEPENDENT_REVIEW_DIST_SCALE_X.md` (NOT ACCEPTED, F1-F15).

## Environment (out of the locked profile)

| Item | Value |
| --- | --- |
| Code revision | `4cc2afcb9f384ca3ab8a3b541b22d408307167a2` (`development`) plus the uncommitted change listed under "Code state per run" |
| Server | **native PostgreSQL 17.6 on Windows** (`x86_64-windows`, MSVC), throwaway cluster, `initdb` with local trust auth, listening on `127.0.0.1:5434` only, created and deleted by this session |
| Client | psycopg 3.3.4 (libpq 180003) from the existing extra `integrations-postgresql` |
| Not used | Docker (frozen), RabbitMQ, Celery. The service `postgresql-x64-17` (port 5432) was not touched or contacted |
| Configuration | environment variables only: `INTERGRAX_POSTGRESQL_DSN` (no password), and from run 3 `DIST_SCALE_X_ACTUAL_ENV_LABEL` |

The locked profile names Docker `postgresql:16.6` + `rabbitmq:3.13-management` (`tests/qualification/dist_scale_x/_p2_support.py`, `LOCK_ENV_DEFINITION`). **All evidence below is out of profile**: other PostgreSQL major version, no container, no broker. It is not evidence for the locked profile and must not be cited as such.

## Runs

All runs: `uv run pytest <files> -rs -q --tb=short` through `scripts/hooks/igx_bounded.py`. Logs and manifests with digests are in `evidence_dist_physical_20261212/` (`SHA256SUMS.txt`). `.tmp` copies are not evidence.

| Run | Files | Result | Environment label in the manifests | Why it was run / repeated |
| --- | --- | --- | --- | --- |
| pgphys1 | the 7 files of pgphys2 | **0 tests ran**, exit 4: `Unknown config option: cache_dir` | none | I added `-p no:cacheprovider`, which this repository's pytest configuration rejects. Error in my command line, no product or test result. Log: `logs/pgphys1.log` |
| pgphys2 | `p4_physical_crash.py`, `p4_physical_restart.py`, `wl_05_persistence_heavy.py`, `wl_02_hot_tenant_p3.py`, `wl_03_hot_key_contention.py`, `p5_j_evidence_contract.py`, `p5_resource_exhaustion.py` | **16 passed, 1 skipped**, 702.45 s. Skip: `_p2_support.py:111` "RabbitMQ broker not ready" (reached through `require_p2_infra`; `p5_resource_exhaustion.py:98` is the only file of the set that calls it through `require_p5_infra`) | **wrong**: WL-2 and WL-3 manifests carry the locked Docker label (`postgresql:16.6 + rabbitmq`) although the server was native 17.6 | first real run. Mislabel found when reading the manifests, fixed in the harness (below). Log: `logs/pgphys2.log` |
| pgphys3 | `wl_02_hot_tenant_p3.py`, `wl_03_hot_key_contention.py` | **1 failed, 1 passed**, 239.08 s. **WL-2 FAILED**: `P3 hot share out of envelope: measured=0.8909 target=0.85 tol=+-0.04` (`p3_task_load.py:116`). WL-3 passed | corrected label (`ACTUAL RUN ENVIRONMENT (out of locked profile)`) | rerun to get correctly labelled WL-2/WL-3 manifests. Log: `logs/pgphys3.log`. No WL-2 manifest is written for a failed run |
| pgphys4 | `wl_02_hot_tenant_p3.py` | 1 passed, 198.35 s, measured hot share 0.8667, p95 1906 ms | corrected label | repeat of the pgphys3 WL-2 failure on a quiet machine. Log: `logs/pgphys4.log` |
| pgphys5 | `wl_02_hot_tenant_p3.py`, exactly once, from the clean committed revision `86b896c34` (fixed hot-share generator) | **1 passed**, 196.50 s. Manifest `wl02-p3-92fd56364304` (valid): 118 hot + 20 cold = 138 submitted, measured hot share 0.8551 (window [0.81, 0.89]), p95 1954 ms (hot 1969 ms, cold 1781 ms) | corrected label | required run after the generator fix; not repeated. Log: `logs/pgphys5.log` |
| tlx | `tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py` | **18 passed, 1 failed**, 30.80 s. Failed: `test_pg_bounded_query_cancel_during_streamed_fetch` (`assert cancel_error is not None`, line 239) | n/a | TOOL-LIFE-X L3 physical, first run. Log: `logs/tlx.log` |

After `tlx`, that one test was run alone three times with the same DSN (not logged to files): 1 failed, 2 passed. A plain psycopg `cancel()` during a single long statement in a separate script returned `QueryCanceled` after 0.38 s.

### Code state per run

- pgphys1, pgphys2: committed revision only (no change in the tree).
- pgphys3: tree contained the label change (`_p2_support.py`) only.
- pgphys4: started while the tree also contained **an uncommitted change to `p3_task_load.py`** (an exact-pattern check and a share check only for 61 or more submissions). I reverted it during the run, before commit, because the order was not to change thresholds. The pytest process had already loaded the modified module. **pgphys4 is therefore not a pass of the committed WL-2 gate as written.** The measured share 0.8667 lies inside the committed window [0.81, 0.89] and the run submitted well over 30 tasks, so the committed gate would have accepted it, but that is an inference, not a measurement of that code. The change is not part of this PR.
- pgphys5: clean tree at `86b896c34` (the revision of this branch with the generator fix), label variable set. This is the run that counts for WL-2 on the fixed generator.

## Findings

**WL-2 missed its threshold in pgphys3 (finding, not erased by later passes).** Measured hot share 0.8909 against the window 0.85 +- 0.04 = [0.81, 0.89] (`p3_task_load.py`, target 17/20, tolerance 0.04, check from 30 submissions). The result and the thresholds stay in the record; pgphys4 (0.8667) is **not** a pass of the committed gate (see Code state) and does not erase it.

Cause, verified by computing the old generator (not by repeating the run): `p3_use_hot_bucket` sent 17 hot ticks and then 3 cold ones in every 20, so the share depends only on the number N of submitted tasks, not on the product. Evaluated for N = 30..400 it leaves [0.81, 0.89] for N = 30-37, 55 and 56 only; 0.8909 is exactly 49/55. The run submitted 55 tasks (hot 49) because throughput was low, so the failure was a harness defect of the generator, not a product defect. (An earlier hypothesis here, that a concurrent unit-test run of mine slowed the machine, is not needed to explain the value and is not claimed.)

Fix (commit `86b896c34`, `tests/qualification/dist_scale_x/p3_task_load.py`): the cold ticks are spread evenly (`(t*3)//20` changes at a cold tick), still exactly 17 hot in every 20, so the hot share of any prefix of N ticks differs from the target by less than 1/N (below 0.034 for N >= 30). Cold tenants are now rotated with their own counter (`p3_cold_tenant`), because `tick % len(cold)` could starve a cold tenant once cold ticks are evenly spaced. Target, tolerance, the minimum of 30 and every assertion are unchanged. Unit test `test_p3_hot_pattern_share_in_envelope_for_every_prefix_and_cold_tenants_all_served`: new generator inside the window for every N from 30 to 2000, exact 17/20 in each of 100 periods, every cold tenant served; the old pattern is shown to fall outside the window for exactly N = 30-37, 55, 56 in that range.

New run pgphys5 (one run, from the clean committed revision, not repeated for a pass): passed with 0.8551. pgphys4 remains a non-pass of the committed gate as stated above.

**WL-2/WL-3 environment mislabel (defect, fixed).** `LOCK_ENV_DEFINITION` was a constant claiming Docker `postgresql:16.6 + rabbitmq:3.13`, copied into every P2, P3, P5 and P6 record and manifest regardless of the real server. Fix at the root, one place: `tests/qualification/dist_scale_x/_p2_support.py` appends `; ACTUAL RUN ENVIRONMENT (out of locked profile): <label>` when `DIST_SCALE_X_ACTUAL_ENV_LABEL` is set; without it the string was unchanged at the time of this run (T2 correction below: it now states that the environment is not declared). Test: `test_actual_environment_label_is_part_of_the_environment_definition` in `test_dist_scale_x_review_defects.py` (runs 2 subprocesses). The two manifests of pgphys2 (`wl02-p3-f7e057e1d86d`, `wl03-hot-06cf5f6971c4`) keep the wrong label and **must not be cited**; use `wl03-hot-2537c10bb214` and, for WL-2, `wl02-p3-92fd56364304` (pgphys5). Corrected (ECS-S5-34-T2, finding E3 of `INDEPENDENT_REVIEW_S5_34_V.md`): the run that did not pass is **pgphys3** (hot share 0.8909, no WL-2 manifest); `wl02-p3-415fcdbb892f` belongs to **pgphys4**, which passed as a pytest run (1 passed, hot share 0.8667) but with an uncommitted change in the tree (see Code state).

**Provenance and label corrections (ECS-S5-34-T2, findings E1 and E2 of `INDEPENDENT_REVIEW_S5_34_V.md`; no manifest, log or `SHA256SUMS.txt` was edited).**

- E1: manifest `wl02-p3-92fd56364304` binds `code_sha` `86b896c34370`. That commit is **not an ancestor of `development`** (it was squashed into `16533be31`, #1655); the manifest therefore binds to a revision that cannot be checked out from `development`. Cite it only with this statement.
- E2: manifests `wl02-p3-f7e057e1d86d` and `wl03-hot-06cf5f6971c4` (pgphys2) carry the Docker `postgresql:16.6 + rabbitmq:3.13-management` label, i.e. a locked-profile label, although the run was native PostgreSQL 17.6. They remain in the evidence directory and in `SHA256SUMS.txt`, and **must not be cited as locked-profile evidence**.
- Harness: when `DIST_SCALE_X_ACTUAL_ENV_LABEL` is unset, `LOCK_ENV_DEFINITION` now ends with `ACTUAL RUN ENVIRONMENT NOT DECLARED` (the harness does not detect the environment), so a new manifest never silently claims the locked profile. Test: `test_actual_environment_label_is_part_of_the_environment_definition`. Old manifests are unchanged.

**TOOL-LIFE-X: flaky cancel test (not fixed here; handled by another agent on a separate PR).** `test_pg_bounded_query_cancel_during_streamed_fetch` failed once in the 19-test run and once in three isolated runs (2 of 4 runs failed overall, counting the first). `fetch_query_bounded` (`intergrax/integrations/providers/relational_store/postgresql/adapter.py:63-103`) reads through a named server-side cursor with `itersize = 1`, so each row is a separate `FETCH` statement; the test calls `conn.cancel()` once at 0.35 s (`tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py:236-238`). A cancel that arrives between two `FETCH` statements has no running query to hit and is lost; the 500-row query (about 25 s) then outlives the 15 s join and `cancel_error` stays `None`. That cause is inferred from the code and the symptom, not proven. Whether the defect is the test (cancel once) or the product (cancel not sticky across statements) is a design decision. Both files are outside this item's write set (`tests/unit/tools`, `intergrax/`). **TOOL-LIFE-X L3 physical is therefore not a clean pass on this evidence.** Not run on a Docker PostgreSQL either.

## Evidence produced (all valid under the repository's manifest validator)

`load_and_validate_manifest_file` (`tests/qualification/dist_scale_x/evidence_manifest.py:289`) returned no violations for 13 of 13 manifests in `evidence_dist_physical_20261212/manifests/`: `p4-g-g-01` to `p4-g-g-06`, `p4-h-restart-4415dcff1a9e`, `wl05-p4-e714dbc41223`, `wl02-p3-415fcdbb892f`, `wl02-p3-f7e057e1d86d`, `wl03-hot-06cf5f6971c4`, `wl03-hot-2537c10bb214`, `wl02-p3-92fd56364304`. `write_manifest` also validates before writing, so a manifest cannot be written invalid. Counts: WL-5 90/10 `wl05-p4-e714dbc41223`: 313 writes and 42 reads measured, 0 errors; WL-3 `wl03-hot-2537c10bb214`: 451 submitted, 1 logical effect, 1 unique task id (the earlier run: 526 submitted, same 1 and 1); WL-2 `wl02-p3-415fcdbb892f`: p95 1906 ms, hot share 0.8667. G-01 to G-06 crash boundaries and the H restart passed with manifests, which matrix rows 7 and 8 (review F5) lacked for the earlier runs. This is new evidence at `4cc2afcb9` on native PostgreSQL 17.6, not a replacement of the cited runs.

## Not run: needs RabbitMQ/Celery, Docker or more time

| Target | Needs | Where |
| --- | --- | --- |
| P2 WL-1/WL-2 L3/L4 (7 tests) | RabbitMQ broker on 5672 | `test_dist_scale_x_p2_l3_l4_qualification.py:128,151,199,293,323,399,480`; `_p2_support.py:107-111`; `P2_RABBIT_PORT = 5672` at `:34` |
| WL-4 HTTP physical (3 tests) | RabbitMQ (via `require_p3_infra` = `require_p2_infra`) | `wl_04_http_physical_qualification.py:37,104,120`; `_p3_support.py:51-52` |
| WL-6 retry storm, broker storm | RabbitMQ/Celery | `wl_06_retry_storm.py:28`; `wl_06_rabbit_broker_storm.py:87` |
| P4 PG pause fault (F-STORAGE) | Docker (`docker pause`, container `intergrax-postgresql`) | `p4_physical_faults.py:30-31,53`; `_p4_support.py:39-50,154-161` |
| P5 PG pause, RabbitMQ outage (F7, F8) | RabbitMQ and Docker | `p5_network_unavailable.py:149-150,196-197`; `_p5_support.py:39-47` |
| `p5_resource_exhaustion.py` (1 skip in pgphys2) | RabbitMQ (`require_p5_infra`) | `p5_resource_exhaustion.py:98` |
| P6 chaos N-01..N-05 | RabbitMQ; N pg_pause and rabbit_stop also Docker | `p6_chaos_matrix.py:28-30` |
| WL-7 soak (F2, F3) | RabbitMQ and PostgreSQL, Celery app (`testing_support.dist_scale_x_p3_wl6_celery_app`); 1 h and 4 h are duration, **4 h (14400 s) NOT PROVEN, 1 h not run** | `wl_07_soak_mixed_load.py:72-73,78-81`; `_p6_support.py:29` default 120 s |

Review findings still open after this run: F2, F3 (WL-7 profile, monitoring), F7 and F8 (pause and outage under load), F11 (a fully skipped batch still counts as passed), F12 (chaos matrix delegation), and the physical re-run of P6 manifests for F1 (no P6 manifest was produced here). F4, F6, F13, F14 and F15 are record or process findings in `docs/.../qualification/DIST_SCALE_X_*.md`, outside this item's write set. F9 and F10: `p5_j_evidence_contract.py` passed, `p5_resource_exhaustion.py` was skipped.

### Can an existing route run them?

- CI: no workflow under `.github/workflows` starts PostgreSQL or RabbitMQ (no `services:` key in any file) and none references `dist_scale_x` (the profiles of `unit-tests.yml` run `pt_b01`, `pt_b02`, `pt_v03`, diagnostics). No existing CI profile can run these targets.
- Local: the only repository routes that provide RabbitMQ are Docker Compose files (`infra/docker/rabbitmq/docker-compose.yml`, `infra/integration/docker-compose.yml`; the provenance records `DIST_SCALE_X_P2_PHYSICAL_PROVENANCE.md` and `..._P3_...` name `intergrax-rabbitmq`). Docker is frozen by the Operator. Whether a native RabbitMQ installation exists on this machine was not checked; port 5672 was not listening. No approved native route exists that I could find.

## The four LOW notes

None is settled here.

- **SKILL-X R7** (wording "D1-D7 and D9 were corrected"): the text is in `docs/project/maintainers/qualification/SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md:182`, outside this item's allowed writes (the ECS-S5-34 directory, `tests/qualification/dist_scale_x/**`).
- **SKILL-X R8** (`NOT_COMPOSED` mark for `EX-D1-06` in `intergrax/skills/`): a product change and an exception condition of the residual register; not a proven defect of this item and not simple.
- **TOOL-LIFE-X R-1** (`with_idempotency_store`, `invoker.py:307-330`): a lifecycle and fail-closed fix in a tool invoker; needs its own tests and design, not a local simple edit.
- **TOOL-LIFE-X R-2** (`ThreadPoolExecutor` at `invoker.py:247`, process exit blocked by a hung worker): the review itself states that it needs process isolation or an external supervisor.

## Cleanup

The throwaway cluster is stopped and `.tmp/session/ecs-s5-34-dist/pgdata` is deleted at the end of this session, also on failure (see the PR description for the confirmation).

A second throwaway cluster (same port, new data directory) was created for pgphys5, stopped and its data deleted afterwards. Port 5435 and the service `postgresql-x64-17` were not touched.
