# ECS-S5-34: physical run on local Docker, part 3 (2026-12-31)

This record sets no qualification status, no finding disposition and no `PASS`. Parts 1 and 2 and earlier records are unchanged. An independent review decides what the runs show.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-DK3. Consent: OPD-140.

Scope: the five J reuse citations that P5 reported as "NOT RUN, not a pass" in parts 1 and 2 (R-J-REUSE-STALE), and one rerun of P5.

## Citations re-pointed

Commit `3edb225a0a189d08b851aeb35680e8b3892675c3` changes the five SHAs in `tests/qualification/dist_scale_x/p5_j_evidence_contract.py` (`J_REUSE_EVIDENCE`) from `8656fb7d8` / `e6020efc3` to `878edcfddc5cf5fdff3d91b46d9d438fcfb1c3dc`, the code under test of part 2. The contract function, the skip rule, the assertions and the cited function names are unchanged.

Evidence per entry, all from batch P3 of part 2 (`evidence_dist_docker_20261231_part2/`). Test results are the `run=dk2-p3` lines of `logs/outcomes.log`; every manifest named has `code_sha` `878edcfddc...` and disposition `PASS` as written by the harness. The blob of each cited test file is the same at `878edcfddc` and at the commit above.

| Entry | Cited test | Result in `dk2-p3` | Manifest | Test file blob |
| --- | --- | --- | --- | --- |
| J-01 | `wl_03_hot_key_contention::test_p3_wl03_hot_idempotency_key_single_logical_effect` | passed, 153.68 s | `wl03-hot-ec1f07e5c087` | `a2a4a2f2b5` |
| J-02 | `wl_06_rabbit_broker_storm::test_p3_wl06_rabbit_m_celery_dispatcher_retry_storm` | passed, 125.43 s | `wl06-rabbit-738c6a5f37c9` | `11e5ab65cd` |
| J-04 | `wl_04_http_physical_qualification::test_p3_wl04_lost_ack_single_logical_effect` | passed, 1.48 s | `wl04-lost-ack-d5d03d44a755` | `b2d9e50b3e` |
| J-07 | `wl_06_retry_storm::test_p3_wl06_retry_storm_http_invoker_supplementary` | passed, 186.37 s | `wl06-storm-8c253904e23a` | `fb523d43dc` |
| J-08 | `wl_04_http_physical_qualification::test_p3_wl04_http_scenario_classes` | passed, all four cases | `wl04-ok-aaa5918fc46f`, `wl04-http-503-25148fc9a99d`, `wl04-slow-deadline-2010c2c78386`, `wl04-fault-mix-1b43431e871f` | `b2d9e50b3e` |

`test_dist_scale_x_review_defects.py` is unchanged; its controls for a stale and an unknown SHA do not depend on the old citations. One run at the content of the commit above, before committing: 76 passed (`logs/dk3-review-defects.log`).

## P5 rerun

- Code under test: `3edb225a0a189d08b851aeb35680e8b3892675c3`, clean committed tree; the three manifests carry this `code_sha`.
- Same containers, images, host, environment and command as part 2: `python -m pytest tests/qualification/dist_scale_x/test_dist_scale_x_p5_qualification_batch.py -v`. Bounded at 1800 s (part 2: 3600 s). `DIST_SCALE_X_ACTUAL_ENV_LABEL` was unset. Nothing was pulled. Both containers are left running.
- One run. An earlier start attempt was refused by the run script before the test started (2851 MB free RAM, under 3 GB). No `run_qual_wave` process was found before the run. Test processes of other sessions were running on the host around this time.

| Batch | Part 2 (`878edcfddc`) | Part 3 (`3edb225a0a`) | Duration | CPU before / after | Free RAM MB before / after | `pg_stat_database.sessions` before / after | `TIME_WAIT` on 5434 before / after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P5 | 4 passed, 5 skipped | 9 passed, 0 failed, 0 skipped | 171.84 s | 100 / 100 % | 3367 / 5299 | 157643 / 157978 | 0 / 281 |

The nine tests: `p5_network_unavailable.py` 2 (PostgreSQL pause, RabbitMQ outage), `p5_j_evidence_contract.py` 6 (J-01, J-02, J-04, J-07, J-08 and the stale replay gap test), `p5_resource_exhaustion.py` 1.

The three manifests claim the locked profile without verifying it (`ACTUAL RUN ENVIRONMENT NOT DECLARED`) and are marked `ENVELOPE_ONLY`, `NOT_LOCKED`, as in part 2.

## Limits

- The five J entries are reuse checks: they verify that a citation resolves. They do not run the cited tests. The physical evidence behind them was produced at `878edcfddc`, not at the current revision.
- Between `878edcfddc` and `3edb225a0a`, under `tests/qualification/dist_scale_x`, `testing_support` and `intergrax`, these paths changed: `p5_j_evidence_contract.py` (the citations) and seven Kafka files (`intergrax/integrations/providers/message_bus/kafka/`: `bundle.py`, `config.example.yaml`, `config.py`, `opens.py`; `intergrax/queueing/providers/kafka/`: `confluent_kafka_topic.py`, `kafka_delivery.py`, `kafka_worker.py`). `testing_support` did not change. The contract compares the test file only, so it does not notice changes of the code under that test.
- Merge condition: `878edcfddc` must stay an ancestor of the revision that runs the contract. Integration needs a merge commit; after a squash or rebase the five entries fail as "not an ancestor of HEAD". At the time of this run `878edcfddc` was not in `origin/development`.

## Evidence

`evidence_dist_docker_20261231_part3/`: logs (paths and user name redacted), manifests (byte copies), `SHA256SUMS.txt` (digests of the committed bytes). Checked before commit for DSN text, credentials in URLs, the user name, home and worktree paths.

## Not run

- The other batches of part 2.
- WL-7 (`wl_07_soak_mixed_load.py`), `test_dist_scale_x_p6_qualification_batch.py` and the 4 h soak.
