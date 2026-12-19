# EC-Q2B independent verification receipt at 49811694f (EC-05, EC-06, EC-07)

## Revision and role

- Revision verified: `49811694f` (`origin/development`; includes #1361 `75128ba94` and #1362 `97bfd801f`). The working tree was clean before this file was added.
- Role: independent verifier (plan step W1-V1). The verifier authored none of the product code in #1361 or #1362. No product or test code was changed; this file is the only change.
- Environment: Windows 11, Python 3.12.11, about 19 GB free RAM at start, three sequential `uv run pytest -q` invocations, no `-n`. Raw logs: `.tmp/proof/ec-q2b/` (`b1_unit.log`, `b2_integ.log`, `b3_smoke.log`; not committed).
- Acceptance text: `ENTERPRISE_CAMPAIGN_ROADMAP.md` section 6, rows EC-05, EC-06, EC-07.

## Commands and counts

| Run | Paths | Result | Exit |
| --- | --- | --- | --- |
| B1 | `tests/unit/runtime/replay/test_sqlite_replay_store.py`, `tests/unit/runtime/governance/test_post_run_governance_binding.py`, `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`, `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py`, `applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py`, `.../test_strict_factory_post_run_governance.py`, `.../test_runtime_policy_bundle_source.py` | 94 passed, 1 warning | 0 |
| B2 | `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py`, `.../test_prod_q_ec05_strict_identity_agreement.py`, `tests/qualification/state_x/test_state_x_final_r1_closed_world.py`, `.../test_state_x_r3_auxiliary_durable_state.py`, `tests/unit/applications/shared/test_strict_host_dependency_concurrency_admission.py`, `tests/unit/applications/governed_contractor/test_prod_q_r1_r5_strict_gca_startup.py`, `.../test_prod_q_r1_r6_strict_gca_lifecycle.py`, `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` (`-rs`) | 358 passed, 5 skipped, 1 warning | 0 |
| B3 | `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py`, the EC-06 HTTP smoke file, the EC-05 identity file (`-v`) | 7 passed, 1 warning | 0 |

Skips: 5, all `could not import 'redis'` at `tests/qualification/state_x/_r3_r2_support.py:278` (STATE-X R3 auxiliary suite). They are unrelated to the EC-05/06/07 clauses and are not counted as passes.

## EC-06 clauses

| Clause | Code | Test | Verdict |
| --- | --- | --- | --- |
| SQLite stores bound to an explicit path and non-empty tenant; no default or in-memory path | `intergrax/runtime/replay/sqlite_replay_store.py:34-40` | `tests/unit/runtime/replay/test_sqlite_replay_store.py:36` | PASS |
| Read after reopen | `sqlite_replay_store.py:68-75` (connection per call) | `test_sqlite_replay_store.py:24` | PASS |
| Foreign tenant raises | `sqlite_replay_store.py:63-65` | `test_sqlite_replay_store.py:41` | PASS |
| Unknown run raises | `sqlite_replay_store.py:99`, `:129` | `test_sqlite_replay_store.py:41` | PASS |
| Unreadable row raises | `sqlite_replay_store.py:132-155` | `test_sqlite_replay_store.py:72` (parametrized payloads) | PASS |
| Use after close raises | `sqlite_replay_store.py:60-61`, `:68-71` | `test_sqlite_replay_store.py:41` | PASS |
| Run record saved before post-run governance evaluates | `intergrax/runtime/governance/post_run_governance_binding.py:158-205` (stage "run record save", then `invoke_post_run_governance`) | `tests/unit/runtime/governance/test_post_run_governance_binding.py:104` | PASS |
| Failed save, failed evaluation, no verdict, BLOCK and blank ids each fail the run | `post_run_governance_binding.py:196-210` | `test_post_run_governance_binding.py:123` (7 parametrized cases) | PASS |
| Two governance authorities rejected | `intergrax/runtime/nexus/nexus_loop.py:349-350` | `test_post_run_governance_binding.py:161` | PASS |
| Default without a binding keeps current behaviour | `nexus_loop.py:888-889` | `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py:140` | PASS |
| Durable module classified in STATE-X; closed-world gate passes | `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py:3099` (`path:intergrax/runtime/replay/sqlite_replay_store.py`, `outside_state_x`) | `tests/qualification/state_x/test_state_x_final_r1_closed_world.py` (green in B2) | PASS |
| Armed on the UAEP path with the same fail-closed verdict | `nexus_loop.py:1020`, `:1052` (`_apply_post_run_governance`) | `test_post_run_governance_binding.py:209`, `:249`; `test_prod_q_ec06_strict_post_run_governance_nexus_loop.py:122`, `:139` | PASS |
| No terminal success event before the verdict; blocked run ends in terminal failure | `nexus_loop.py` `_publish_terminal_runtime_event` | `test_prod_q_ec06_strict_post_run_governance_nexus_loop.py:171` (published states equal `[FAILED]`) | PASS |

## EC-07 clauses

| Clause | Code | Test | Verdict |
| --- | --- | --- | --- |
| Governance composed from the host's own authorities (bundle, replay over the loop's trace db, metrics, history, actions) | `applications/governed_contractor_application/host/strict_post_run_governance_composition.py:93-147` | `.../tests/host/test_strict_post_run_governance_composition.py:70` | PASS |
| Missing path, tenant, config or bundle fails closed | `strict_post_run_governance_composition.py:72-90`, `:106-113`, `:150-186` | `test_strict_post_run_governance_composition.py:88`, `:95`, `:100`, `:105`; `test_strict_factory_post_run_governance.py:32` | PASS |
| Foreign tenant fails at the run-record write, before metrics are read or saved | `post_run_governance_binding.py:182-196` | `test_strict_post_run_governance_composition.py:159` (no `get_recent` or `save` call; 0 rows in both databases) | PASS |
| Actions logging, alerting, blocking in that order | `strict_post_run_governance_composition.py:143` | `test_strict_post_run_governance_composition.py:70` (type list order) | PASS |
| History window 20 | `strict_post_run_governance_composition.py:45`, `:144` | `test_strict_post_run_governance_composition.py:153` | PASS |
| No default thresholds | `intergrax/runtime/replay/policy_config.py:6-12`, `intergrax/runtime/governance/history_policy_config.py:6-8` (all `None`/False); `host/settings.py:83-87` (no defaults; composition raises when absent) | `test_strict_post_run_governance_composition.py:118-146` | PASS |
| ALLOW run completes, BLOCK run fails; blocked only by an actual BLOCK | `post_run_governance_binding.py:202-203` | `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_http_smoke.py:84` (`max_steps=1000` completed; `max_steps=0` failed, empty answer, verdict `blocked: ['Too many steps']`; strict posture witnessed) | PASS |
| GCA host smoke 3/3 with completed authenticated `external_contractor.adapt` run | capability set in `tests/qualification/prod_q/_prod_q_strict_http_invocation_identity_support.py:497` | `test_prod_q_ec06_strict_post_run_governance_http_smoke.py:51` (3 authenticated runs, `state == completed`, 3 distinct run ids in SQLite); `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py:203` | PASS (in-process ASGI and real SQLite; OTLP log exporters patched to accept export because no collector exists, as the test states) |
| Injection and strict launcher regressions | - | `tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py`, `test_prod_q_r1_r5_strict_gca_startup.py`, `test_runtime_policy_bundle_source.py:105` | PASS with caveat (note 1) |

## EC-05 clauses

| Clause | Code | Test | Verdict |
| --- | --- | --- | --- |
| Instance-scoped typed authority | `host/production_external_work_composition.py`, `host/strict_external_work_host_wiring.py` | `test_strict_factory_post_run_governance.py:86`; `test_runtime_policy_bundle_source.py:105` | PASS with caveat (note 2) |
| Real TOOL dependency-concurrency admission | shared dependency admission materialization | `tests/unit/applications/shared/test_strict_host_dependency_concurrency_admission.py:32`, `:42`; `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py` (green in B2) | PASS |
| Immutable bundle distinct from live policy, with real id and provenance | `host/runtime_policy_bundle_source.py:19` | `test_runtime_policy_bundle_source.py:39` (id, revision, digest), `:47-98` (missing, unreadable, tampered, no digest, pin mismatch fail closed); `test_prod_q_ec05_strict_identity_agreement.py` asserts `bundle_id`, `bundle_version`, `bundle_digest` | PASS |
| Same-instance authorization boundary, evaluator and durable stores | `host/production_external_work_composition.py` | `test_prod_q_ec05_strict_identity_agreement.py:40-49` (`is` checks on boundary, evaluator, adapter boundary, four host stores); `test_strict_factory_post_run_governance.py:86` | PASS |
| Tenant, principal, run and revision identity carried through | - | `test_prod_q_ec05_strict_identity_agreement.py:51-63` | PASS |
| Absent or mismatched dependency fails closed | - | `test_prod_q_ec05_strict_identity_agreement.py:64-80` (other tenant and other principal resolve nothing); `test_runtime_policy_bundle_source.py:105`; `test_strict_host_dependency_concurrency_admission.py:32` | PASS |

## Per-row verdict

| Row | Verdict |
| --- | --- |
| EC-05 | VERIFIED at 49811694f (caveat: note 2) |
| EC-06 | VERIFIED at 49811694f |
| EC-07 | VERIFIED at 49811694f (caveat: note 1) |

No FAIL and no UNAVAILABLE clause. The GCA smoke needed no unavailable infrastructure.

## Notes and residual limits

1. The roadmap names "injection and strict launcher regressions" without file names. The verifier mapped them to the strict GCA startup and lifecycle suites and the injected-authority rejection test. If a different suite was meant, that mapping is a GAP to confirm.
2. No test is named for a typed-authority class as such; the clause is evidenced through the same-instance and injected-authority tests.
3. History ratio rules and `fail_on_answer_change` are rejected at composition by design (counts are not persisted), so strict hosts can only use token, LLM-delta, tool-count and step thresholds, and only with `block_on_breach`.
4. The 5 redis skips (STATE-X R3 auxiliary) were not executed.
5. Some line numbers in the test column are approximate to the start of the cited test function or assertion block; cited code lines were read at 49811694f.
