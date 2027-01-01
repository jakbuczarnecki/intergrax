# ECS-S5-34-V4: independent review of the DIST-SCALE-X physical runs, and of TOOL-LIFE-X and SKILL-X since their last review

## Identity, subject and limits

| Field | Value |
|---|---|
| Reviewer | AI session, `igx-reviewer` sub-agent, model `claude-opus-5-6`. Not an external audit (OPD-116). I wrote none of the reviewed work. |
| Date | 2027-01-01 |
| Candidate | `64b4f5b1ecbf58854de4b8a97eebb026d22bad4e` |
| Root R | `D:\Projekty\_wt\intergrax\ec-integration`. All paths below are relative to R. |
| D, T, Q | D = `docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-34`; T = `tests/qualification/dist_scale_x`; Q = `docs/project/maintainers/qualification` |
| Method | Reading only. I had no shell and executed nothing. |

I relied on these inputs from the orchestrator and did not recompute them:
- **Ancestry:** `ancestry.txt` lists all seven tested revisions as ancestors of the candidate.
- **Checksums:** `checksums.txt` reports 0 bad files in 9 evidence folders.
- **Diffs:** the prepared diff and log files.

I checked the order of integration separately in the worktree reflog.

## Verdicts

| Program | Verdict |
|---|---|
| DIST-SCALE-X | **ACCEPTED WITH RESIDUALS**, only for the examined `ENVELOPE_ONLY` scope (OPD-117). Not accepted as proven: bounded queue and rejection under overload (exit criterion 4 in its proposed wording), absence of memory growth in a soak, and the four-hour soak. |
| TOOL-LIFE-X | **ACCEPTED WITH RESIDUALS** |
| SKILL-X | **ACCEPTED WITH RESIDUALS** |

These verdicts promote no status.

## 1. Runs, revisions and profile

| Part | Revision | Result |
|---|---|---|
| 1 | `b2ffb31304` | P2 and P4 green. P3, P5, P6 chaos and pg-runtime red. |
| 2 | `878edcfddc` | P2, P3, P4, P6 chaos and pg-runtime green. P5 had 5 skipped cases and was reported NOT RUN. |
| 3 | `3edb225a0a` | P5 only: 9 passed, 0 skipped. |
| WL-7 | `6b01ef1c29` | One run, 3604.45 s. |
| 4 | `890947182b` | P2 red (1 failed, 37 passed). P3, P4, P5, P6 chaos and the PostgreSQL groups green. |
| 5 | `b0ce29fc4a` | P2 only: green. |
| 6 | `ba753f2aa7` | Supplementary sustained overload: green. |

**Best current support per phase**

| Phase | Supporting run |
|---|---|
| P1 (L1/L2 catalog and contract tests) | Part 5, inside the P2 selection (`outcomes.log:1-28`). I found no separate P1 batch run. |
| P2 (WL-1, WL-2, dimension C step) | Part 5, plus part 6 for sustained overload. |
| P3 (WL-2, WL-3, WL-4, WL-6) | Part 4, 10 passed. |
| P4 (WL-5, crash, restart) | Part 4, 10 passed. |
| P5 (dimensions I, J, L) | Part 4, 9 passed. |
| P6 chaos (N-01, N-02, N-03, N-05) | Part 4, 4 passed. |
| P6 soak (WL-7) | `6b01ef1c29` only, at one hour. |

`test_dist_scale_x_p6_qualification_batch.py` was never run as a batch.

**Was the code under test that revision?** Probably yes, but this is not fully verified.
- Every manifest I opened carries the `code_sha` its record claims.
- `code_sha()` is `git rev-parse HEAD` (`T/_p2_support.py`). It does not detect uncommitted changes, so a dirty tree would leave no trace.

**Was the profile PostgreSQL 16.6 and RabbitMQ 3.13?** The manifests declare it. They do not prove it.
- `container_service_versions` is empty in every manifest where I read the field.
- The environment text of the manifests I read in full says "declared, not detected" and "ACTUAL RUN ENVIRONMENT NOT DECLARED".
- The harness refuses a detected PostgreSQL version other than 16.6. If detection fails, it lets the run through, and it does not record a successful detection.
- The RabbitMQ version is never checked.
- The P4 manifests (`wl05-p4-*`, `p4-g-*`, `p4-h-*`) name no version or host.
- The part 1 record says server version and image digests were checked outside the harness. That is a statement in a record, not a manifest field.

**Manifests against records.** I compared manifests from parts 4, 5, 6 and WL-7 in detail, and the P5 outage manifests from parts 1 to 3. I found no disagreement with the records. Examples:

| Manifest | Values |
|---|---|
| Part 5 `dim-c-0709b8a91651` | sustainable 8.0889/s, target 12.1333/s, offered 12.0843/s, submitted 726, completed 713 |
| Part 6 `dim-c-overload-2669e4f18752` | capacity 11.383/s, offered 17.011/s, 1022 submitted and succeeded, ended depth 471, drain 44.11 s |
| WL-7 `wl07-soak-a780d5864397` | 30426 operations, 0 errors |
| Part 4 `wl06-rabbit-c655ad82dc54` | 60 logical, 72 physical, 12 retries, 0 duplicate effects |
| Part 4 `p5-i-pg-*` (both) | 30 writes, 5 errors, 25 successes |

## 2. Do the tests prove what the records claim?

Mostly yes, within a narrower meaning than some labels suggest.

- **Red results.** Every `FAILED` and `SKIPPED` line in the `outcomes.log` files matches a result disclosed in the records. I found none left out.
- **Repeated runs.** The part 4 diagnostic rerun also failed, and the record says so.
- **Skips.**
  - The P5 and P6 batches report NOT RUN when a target skips (`T/selection.py:115-124`).
  - The P1 to P4 batches check only the inner return code, so an inner skip would look green.
  - In part 5 this did no harm: `outcomes.log:1-38` lists 38 inner cases, all PASSED.
- **Constants.**
  - `error_rate` is a literal 0.0 (`test_dist_scale_x_p2_l3_l4_qualification.py:177, 277, 385, 461`), although failures are asserted separately.
  - `hot_share` 0.8 is a literal (`:387`).
  - The 30/70 task mix is a payload label that the worker ignores.
- **Weak assertions.**
  - The dimension C backlog check is satisfied by any queue depth above 0 (`T/p2_dim_c_overload.py:109-113`).
  - The drain check accepts `after < before or after == 0` (`:440` of the qualification test).
- **Thresholds.** I found none relaxed after a result. The factor 1.5 and the 12 % band are unchanged.

**Part 4 red, part 5 green: generator repair, not a loosened test.**
- In part 4 the generator offered 6.000/s against a target of 7.983/s and a band of 7.025 to 8.941/s. It did not produce the load the test requires.
- The change paces submissions by real elapsed time. Target, band and assertions stayed the same.
- In part 5 the rate was inside the band. However, maximum depth was 38 and backlog before drain was 1. The step reached its rate but barely overloaded the system, as the part 5 record says itself.

**Narrower than the label**
- **P5-I RabbitMQ outage:** tests publishing and reconnection only. It has no consumer and no check that confirmed messages survived.
- **P5-L resource exhaustion:** tests in-process admission (limit 4, 20 admitted, 140 rejected). It exhausts no broker or host resource.
- **WL-6 storm:** exercises Celery, not `RabbitMQWorker`. The topology text in its manifest still describes the old `auto_ack` poll path.
- **WL-5:** `measure_offered` 4800 is a cap, not observed demand.

## 3. Overload

**The locked text is met. The proposed exit criterion is not met in full.**

| Text | Status | Requirement | Met? |
|---|---|---|---|
| `Q/DIST_SCALE_X_THRESHOLD_LOCK_RECORD.md:58, 69` | Operator-approved, ENVELOPE_ONLY | One bounded step; queue depth is an observed metric | Yes, part 5 |
| `T/catalog.py:279` | Catalog | Exit 4: dimension C, WL-1 and WL-6, L3 | Partly: no WL-6 overload step |
| `Q/DIST_SCALE_X_SAC_PROPOSAL.md:29, 57` | "PROPOSED / NOT FROZEN" | "Bounded queues, fail-closed"; maximum depth, rejection rate | No |
| `Q/DIST_SCALE_X_THRESHOLD_PROPOSAL.md:60` | "PROPOSAL - NOT LOCKED" | "Observe bounded queue; reject/defer semantics" | No |
| `Q/DIST_SCALE_X_THRESHOLD_PROPOSAL.md:40-51` | Same proposal, but says it is active "even before lock" | Unbounded task growth without backpressure is an automatic FAIL | Conflict; see OQ-1 |

- **Code.** `DocumentStoreTaskQueue.enqueue` (`document_store_task_queue.py:547-619`) checks the tenant and the idempotency binding, then writes the rows. It checks no count, depth or rate, and it never rejects for load. It is a durable queue without a bound.
- **Part 6.** Depth rose through the whole load phase (slice means 31.2, 219.6, 429.2) and was 471 when load ended. Everything then drained without loss. This proves absorption and recovery for one bounded burst. It also shows that depth follows the excess load.

Parts 5 and 6 together therefore support "a bounded overload is absorbed and drained". They do not support "queues are bounded" or "excess load is rejected".

Status texts conflict. `DIST_SCALE_X_PARENT_CLOSURE_CORRECTION_W6.md:25` says exit 4 is NOT PROVEN. `PARENT_FORMAL_CLOSURE_RECONCILIATION.md:78` and `PARENT_QUALIFICATION_EVIDENCE.md:22` say ALREADY PROVEN.

## 4. WL-7

**Honesty.** The record is honest. It discloses the growth, the missing raw samples, the absence of memory and latency limits, and that four hours are NOT PROVEN.

**Permission.**
- The one-hour substitute is permitted by `Q/DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md` and by OPD-01.
- OPD-140 renewed it as "the one-hour WL-7 once; no 4 h test". The orchestrator derived OPD-140 from a general consent, and the decision file says so.

**What the PASS means.** The manifest PASS covers errors, correctness and workload profile (`T/wl_07_soak_mixed_load.py:270-272`). No criterion covers growth, and `performance_threshold_metric_ids` is empty. Meanwhile:
- p95 latency per window went 532, 953, 1828, 1625, 2109;
- memory grew by about 579 MiB, and handles grew as well.

**Do the diagnosis and repairs support the explanation?** They make it plausible. They do not prove it. The reflog shows that WL-7 ran before all of these repairs.

| Cause | Repair | Evidence |
|---|---|---|
| C1 handles (future kept after handoff) | `1ceb19322d`; `dependency_attempt_execution_boundary.py:368-373, 461` | Sound by reading, regression tests; handles not measured again |
| C2 audit sink without limit | `1ceb19322d`; capped at 10000 events in `agent_governance/audit.py` | Sound by reading; memory not measured again |
| C3 in-memory causal evidence in the harness | None | Explanation only |
| C4 imports after the first sample | None | Upper estimate only |
| C5 document store reads | Merged at `890947182b`; I attribute it to `0486a92e06` by order of merge | One short run each: 6.59 to 0.53 KiB per slot, append latency flat |

`D/../ECS-S5-42/FIXU_RECORD.md` states that growth was not measured again and no soak was run. `DSQ_RECORD.md` calls its probe a short run on a shared host.

**Unproven without a repeat**
- that memory, handles and latency stay flat for an hour on repaired code;
- that no further cause exists (the diagnosis says "no proof that nothing else grows");
- anything about four hours.

## 5. Currency at the candidate

After `890947182b` the reflog shows only merges of run-record and harness branches. The part 5 and 6 records say product code is identical. I could not run a diff to confirm that.

| Run | Holds at the candidate? | Later changes to what was measured |
|---|---|---|
| Part 1 | Historical only | Product repairs followed its red results |
| Part 2 | Superseded | RabbitMQ consumer and worker, PostgreSQL document store, boundary, audit sink |
| Part 3 | Superseded by part 4 for P5 | Same |
| WL-7 | **Not current** | Boundary, audit sink and document store are all on the measured path |
| Part 4 (except the red P2) | Yes | None seen |
| Part 5 | Yes, for P2 | None seen |
| Part 6 | Yes, for sustained WL-1 overload | None seen |

- **Covered again by parts 4 to 6:** P2, P3, P4, P5, P6 chaos, the PostgreSQL groups, and the rewritten RabbitMQ settlement path (7 broker tests in "live 13").
- **Not covered again:** WL-7, any multi-process load on the rewritten `RabbitMQWorker`, and the separate P6 batch.

## 6. Earlier findings

| Finding | Disposition | Run | What remains |
|---|---|---|---|
| N1, N2 | Settled earlier (V2) | n/a | Nothing |
| N3 / DSX-N3-RES | **Settled** | Parts 2, 4 | Celery consent, OQ-4 |
| N4 / DSX-N4-RES | Accepted by the Operator (OPD-109) | n/a | Nothing new |
| E1, E3 | Settled earlier (V2) | n/a | Nothing |
| E2 / DSX-E2-RES | **Partly settled** | Parts 2 to 6 | The writer ran against a real server. The detected version is not recorded, P4/WL-5 names no environment, and two old manifests stay mislabelled. |
| F1, F4, F9, F11 | Settled earlier per register | n/a | Nothing |
| F2 / DSX-F2 | **Settled at one-hour scope** | WL-7 | Four hours; repaired code |
| F3 / DSX-F3 | **Partly settled** | WL-7 | Monitoring worked and revealed growth, but raw samples were not kept and no limit exists |
| F5 / DSX-F5 | **Settled** | Parts 4, 5 | Environment gap as in E2 |
| F6, F12 | Accepted by the Operator (OPD-111, OPD-110) | n/a | Nothing new |
| F7 / DSX-F7 | **Settled** | Parts 2, 3, 4 | Nothing |
| F8 / DSX-F8 | **Partly settled** | Parts 2, 3, 4 | Publisher side done; consumer side and message survival not tested |
| F10 / DSX-F10 | **Partly settled** | Parts 2, 3, 4 | In-process admission done; no exhaustion on RabbitMQ |
| DSX-WL7-SOAK | **Still blocked** | n/a | 14400 s NOT PROVEN. The one-hour substitute is authorized, but it ran on superseded code. |

The "unblock" texts of these rows in `register_dsx_rows.json` are out of date.

## 7. TOOL-LIFE-X and SKILL-X

**The earlier verdicts still hold.** I read the whole supplied tool and skill diff and the matching candidate code.

- **A call that runs after being reported as not started:** I found no such path.
  - `NOT_STARTED` is returned only if nothing was admitted or submitted (`invoker.py:205`).
  - The marker is set before the durable admission write (`:2229`) and before pool submission, under the same lock that guards shutdown (`:2343-2356`).
- **An effect reported with too much certainty:** I found none. Timed-out queued calls and redrive exceptions end as `UNCERTAIN` (`:2661-2669`).
- **A tenant check that can be passed by:** not on a shipped host, by the evidence I read.
  - The run-tenant check returns silently when neither wiring nor registration names a tenant (`:772-774`). Protection then depends on the handler.
  - The handlers I sampled fail closed, with known gaps. `graph.get_node` returns a node that has no `tenant_id`; raw `graph.run_query` and `database.describe_schema` are also affected.
  - `ECS-S5-42/TOOL_SELECTOR_RULING_2.md` lists the gaps and finds none reachable on a shipped host. OPD-142 accepts them until the first enabling on a multi-tenant host.
- **Skills:** the registry now refuses removals and restores itself after a failure (settles SK-3). Versions were raised (settles SK-4).

**Residuals**
- TS-3 and TS-4.
- SK-1/R8 and SK-2/D7.
- TSD-8: `mark_running` is outside the `try` at `invoker.py:2401`.
- The redrive findings F1 and F2 from `INDEPENDENT_DELTA_TSH.md`, accepted by OPD-138 while there is no product caller.

## 8. Decision OPD-02 and A2-001 / A2-002

**The review part is met only conditionally.** The result is positive with residuals. It counts for internal acceptance if this candidate is the final EC candidate (OPD-116). If product code changes before the joint revision, the affected part needs a delta review.

Still missing:
1. The joint qualification revision (ECS-S6-01), with this candidate as an ancestor.
2. CUR-B3, then CUR-B5, which A2-001 waits for.
3. For A2-002: re-audits of the corrected stage revisions at exact SHAs, or an Operator decision accepting the independence of the existing ones. This review does not replace them.
4. Joint CI, once (OPD-131), and publication by merge commit after ARCH-FREEZE (OPD-133).
5. A disposition for every row still EXACT_BLOCKED, because a blocker is not a disposition (OPD-118).

A2-001 and A2-002 cannot close on this record alone.

## Findings

No HIGH findings.

| ID | Severity | Location | Defect | Failure scenario | Settled by |
|---|---|---|---|---|---|
| V4-1 | MEDIUM | `document_store_task_queue.py:547-619`; `D/PHYSICAL_DOCKER_RUN_20270101_PART6_OVERLOAD.md` | The queue has no admission limit, and overload evidence shows no rejection or producer backpressure | A producer stays above capacity; depth, storage and waiting time grow until the database or deadlines fail, and no caller is refused | A limit with a rejection test on the locked profile, or OQ-1 |
| V4-2 | MEDIUM | `D/PHYSICAL_DOCKER_RUN_20270101_WL7.md`; `D/WL7_GROWTH_DIAGNOSIS.md` | The only soak ran before the C1, C2 and C5 repairs and showed growth; its PASS has no growth criterion | Another leak, or an incomplete repair, exhausts a long-running worker while the program cites a soak PASS | A one-hour repeat at the joint revision with samples kept and a growth limit set beforehand, or OQ-2 |
| V4-3 | LOW | `T/_p2_support.py:74-86`; `T/evidence_manifest.py` | Detected version not recorded, failed detection allowed, RabbitMQ never checked, P4 names no environment | A run on another broker version yields the same manifest as a run on the locked profile | Record detected versions and fail when unknown |
| V4-4 | LOW | `T/_p2_support.py` (`code_sha`) | Uncommitted changes are not detected | A run on locally edited code is attributed to a clean commit | Record or refuse a dirty tree |
| V4-5 | LOW | `T/test_dist_scale_x_p1_qualification_batch.py:28`, and the same line in the P2, P3 and P4 files | The batch passes when inner cases skip | Infrastructure is down, cases skip, and the batch reports "1 passed" | Use `run_selection_batch` as P5 and P6 do |
| V4-6 | LOW | `T/p5_network_unavailable.py` | The RabbitMQ outage test has no consumer and does not check message survival | Confirmed messages are lost in a broker restart and the test stays green | Count confirmed against delivered messages |
| V4-7 | LOW | `T/p5_resource_exhaustion.py` | "Resource exhaustion" is in-process admission only | A broker memory or disk alarm blocks publishers in a way never tested | A physical test, or a narrower label |
| V4-8 | LOW | `T/wl_06_rabbit_broker_storm.py` | The storm uses Celery; the rewritten `RabbitMQWorker` has only settlement tests | A redelivery defect under concurrent load is missed | A load test on `RabbitMQWorker`, and a corrected topology text |
| V4-9 | LOW | `integrations/providers/document_store/postgresql/client.py`; `ECS-S5-42/DSQ_RECORD.md:30` | The new index is created only with a new table | An upgraded installation keeps slow reads while the evidence shows fast ones | Run the documented statement as an upgrade step, or add a migration |
| V4-10 | LOW | `Q/PARENT_FORMAL_CLOSURE_RECONCILIATION.md:78`; `Q/PARENT_QUALIFICATION_EVIDENCE.md:22` | Exit 4 is ALREADY PROVEN here and NOT PROVEN in the W6 correction | A reader cites the wrong status | Align the texts after OQ-1 |
| V4-11 | INFO | `T/test_dist_scale_x_p2_l3_l4_qualification.py:177, 387, 440`; `T/p2_dim_c_overload.py:109-113` | Constant metrics and a backlog check met by depth 1 | A reader takes `error_rate` 0.0 or the locked step as a measurement of overload | Compute the metrics; cite part 6 for overload |
| V4-12 | INFO | `register_dsx_rows.json` | Unblock texts predate the physical runs | Settled work is scheduled again | Update the rows from section 6 |
| V4-13 | INFO | `invoker.py:772-774, 2401` | Silent return without a named tenant; TSD-8 still present | A new handler without its own binding runs without a tenant check | Covered by the OPD-142 reopening trigger |

## Operator questions

I accept none of these limitations myself.

- **OQ-1 (exit 4).** Is the locked one-step envelope plus part 6 sufficient, with an unbounded queue as an accepted limitation? Or do the "bounded queues" wording and the automatic FAIL rule in the threshold proposal apply, so that a limit must be built?
- **OQ-2 (WL-7 repeat).** Do you consent to one more one-hour WL-7 at the joint revision? OPD-140 allowed it once, and that run is used. Otherwise, do you accept that absence of growth after the repairs is unproven?
- **OQ-3 (four hours).** Do you accept the one-hour substitute as the final disposition of DSX-WL7-SOAK, with 14400 s NOT PROVEN?
- **OQ-4 (Celery).** `OPERATOR_DECISIONS_2026-12-14.md:66-70` notes that Celery was not named in the consent. Is its use in the WL-6 evidence approved?
- **OQ-5 (profile).** Do you accept a declared, unrecorded environment for the existing manifests, or must the runs be repeated after V4-3 is fixed?
- **OQ-6 (F8, F10).** Do you accept publisher-only outage evidence and in-process admission evidence as the scope of these two findings?

## Not checked

- Nothing was executed: no tests, git commands or checksums.
- The actual container images and server versions, and whether any tested tree was clean.
- That product code is identical between `890947182b` and the candidate, beyond the reflog and the records.
- Manifests of parts 1 to 3, apart from the P5 outage values and revision fields. In the other folders I sampled and did not read every manifest.
- `dist_scale_x_since_V2.diff` after line 700, except the sustained overload test. Also most of `wl07_profile.py`, `wl07_monitoring.py` and the P4 crash code.
- In the product diff: Kafka, the P2 clients and factories, the relational session, worker and transport bootstrap, and details of the governance factory.
- The `intergrax/tools` changes as a diff, because only a stat was supplied. I read a sample of candidate code (tenant helpers, vector store, database, graph), not cost, hitl, memory, records, platform or document services.
- A frozen `SAC-DIST-SCALE-X-v1` text. I found only the proposal.
- Tool lifecycle tests recorded as not run (register row NV-1: TL10, the PostgreSQL part of TL13, the Redis tests).
