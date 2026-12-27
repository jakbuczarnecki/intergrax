# ECS-S5-34-TSFD: delta check of the single certainty fact at 87e81e48a

| Field | Value |
| --- | --- |
| Specification | `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 |
| Revision checked | `87e81e48a8b89baff0bfef76aa388dd72007585d` |
| Delta | `c82145cd8e..87e81e48a8` (`invoker.py`, `test_ecs_s5_42_tsf_effect_certainty.py`, two ids in `repin_pdc_x_p7_delta.json`) |
| Previous record | `INDEPENDENT_REVIEW_TOOL_SKILL_DELTA.md` (at `5c928aa23f`); not edited. `intergrax/{skills,tools}`, `runtime/tools`, `runtime/nexus/tools` and its tests are unchanged in `5c928aa23f..c82145cd8e` |
| Reviewer | Claude Code `igx-implementer` sub-agent (model `claude-sonnet-5-6`); did not write the delta and repaired no product code or test |
| Date | 2026-12-26 |
| **Verdict** | **TSD-3 closed. TSD-1 closed for the reported certainty, not closed for the lost retry under the same key (TSD-4, LOW). TOOL-LIFE-X and SKILL-X: ACCEPTED WITH RESIDUALS, for the scope of this delta** |

**AI session review, not an external audit.** The reviewer is an AI session of the same vendor as the sessions that wrote the code and uses the same Git account.

All line numbers below are in `intergrax/runtime/nexus/tools/invoker.py`.

## 1. Can `NOT_STARTED` be reported after an attempt was admitted, queued or run?

**No returned result of one invocation does so.** One raise path settles the ledger that way without any handler run (TSD-7).

| Path | Line | Evidence |
| --- | --- | --- |
| The fact | 2101-2103, 2217-2220 | Set before the admission write; set before `submit`, under the same lock `close` (307-310) and the swap drain (378-383) use to stop the pool, so there is no stop race. These are the only submit sites of an attempt |
| Cancel, admission denial, deadline, backoff, suppression, parent deadline, wiring, concurrency refusal | 1452-1644 | All use `certainty_without_effect()` |
| Timeout, exhaustion | 1663-1693, 1715-1754 | `NOT_STARTED` only from the same fact (question 4) |
| Retries | 1445-1503, 1697 | One boundary object per invocation; the fact is never reset. The `continue` condition is unchanged |
| Nested invocation | 1507-1519 | Own boundary and context token; earlier reentrancy probes unchanged |
| Sanctioned redrive | 2410-2580 | Derives no certainty from the fact; does not set the context variable. Its admission denial returns `NOT_STARTED` about this dispatch only (older) |
| Raise paths | 494-501, 2533-2540 | Settle from `may_have_started`, not from the new fact (TSD-7) |

## 2. Did any path become less safe than at `c82145cd8e`?

**No.** The retry loop is unchanged and `on_post_claim_exception` is unchanged. `classify_idempotency_outcome` (coordinator, line 48) now settles more claimed calls as `COMPLETED`: wiring resolution, external-operation build, and any other error raised inside an attempt before both marks (by reading: authorization refusal or acquire error in the boundary path). In each, nothing was admitted or submitted, so no handler ran. A handler that raises `ToolWiringResolutionError`, a failing open-pool submit and a failing admission write are `UNCERTAIN`. A claimed call refused by a closed invoker stays `ABANDONED` / `UNCERTAIN`, because admission precedes the refusal (probe).

One path is now safer: at `c82145cd8e` a claimed write whose admission write persisted and raised `TimeoutError` returned `NOT_STARTED` and completed the claim; it is now `UNCERTAIN` (same probe on both revisions).

## 3. Early claimed failure

**Confirmed.** SQLite probe: external-operation build fails, ledger `COMPLETED`; with the fault removed the same key returns the stored `RuntimeError: store down` and the handler is never called. A cancel, an admission denial or a concurrency refusal before the first attempt already behaved this way (earlier probe `first`; `after_external_effect`, line 213), as does an error escaping before submit (`on_post_claim_exception`, line 235).

So TSD-1 is closed in what the caller is told, and **changed in form** in what the ledger does: the same key still cannot run. The refusal is now a replayed failure instead of `InvocationUncertaintyError`, and a transient outage is cached. One thing is narrower than before: sanctioned-redrive reconcile deletes `UNCERTAIN` rows but not `COMPLETED` ones (by reading). No duplicate effect is possible; a new key works. An existing release, `abandon_pre_effect_with_claim` (used by the queue workers), is not used by the invoker. Severity **LOW** (TSD-4).

## 4. Timeout branch: two certainties

`timeout_certainty` (1663) reads `may_have_started`; the returned value (1684) reads the new fact. For a claimed call they differ only when the admission write itself raises `TimeoutError`: a not-retry-safe write then returns `TIMEOUT` / `UNCERTAIN` without the `ABANDONED` code, and the ledger is `UNCERTAIN` (probe). **Not harmful**: the safer value decides settlement (TSD-6). The `ABANDONED` return itself can only carry `UNCERTAIN`. For an unclaimed call they differ in the other direction only when `ABANDONED` is not taken, and `timeout_certainty` is then unused; when it is taken, see TSD-5.

## 5. TSD-3: are the gaps pinned?

Yes. 20 of 21 temporary mutations were caught over the 287 invoker tests.

| Mutation | Result |
| --- | --- |
| Admission site skipped; submit site skipped | Caught |
| Admission mark after the write; submit mark after `submit`; mark also on a stopped pool | All caught |
| Helper always `NOT_STARTED`; each consumer ignoring it, one at a time | Caught, except the site at 1483, which by reading is unreachable (1473-1477 give a positive backoff); it also survived in the previous record |
| Wiring, timeout tail, exhaustion, and all three always `UNCERTAIN` | All caught |

The new tests assert ledger state for the early claimed failures and for the uncertain cases, and fail a non-refusal error before submit that is reported `UNCERTAIN` (the M5 gap).

## 6. Fixture ids, and the earlier verdicts

- Both ids name the same unchanged calls: `request.input.model_dump()` moved 1383 to 1382 and `out.model_dump_json()` 2615 to 2607. Both COMPAT-X files that read the fixture pass.
- **TOOL-LIFE-X:** holds; nothing needs revalidation. TS-1 stays closed. R-2 (OPD-105), TS-2, TS-3, TS-4 are unchanged; TSD-1 is replaced by TSD-4 and TSD-5; TSD-3 leaves the list. Mutations M1, M2, M6 and M9 to M12 of the first review are still caught.
- **SKILL-X:** holds. Nothing under `intergrax/skills` changed; SK-1 to SK-4 are unchanged.

## 7. Findings

| Id | Severity | Where | Scenario | Origin |
| --- | --- | --- | --- | --- |
| TSD-4 | LOW | 1570-1594, 1715-1754; coordinator 213 | Keyed side-effect call fails before admission: stored as a completed failure; the same key never runs, also after the fault is gone, and redrive cannot reopen it. Fails safe. | This delta's form of TSD-1; same settlement as older cancel/denial paths |
| TSD-5 | LOW | 1663-1680 | Unclaimed not-retry-safe write, a `TimeoutError` before submit: `ABANDONED` / `UNCERTAIN` although nothing was queued (probe). Contradicts "`NOT_STARTED` exactly when nothing was admitted or submitted". Fails safe. | Older |
| TSD-6 | INFO | 1663-1685 | Claimed not-retry-safe write, admission write raises `TimeoutError`: `UNCERTAIN` without `ABANDONED` code. | This delta |
| TSD-7 | INFO | 494-501, 2533-2540 | Admission write persists and raises, then a later step raises (retry authorization refused): claim `COMPLETED` with `NOT_STARTED`, replayed as such (probe). No handler ran, but the raise path does not count an admission in doubt as the return path does. Same for redrive (by reading). | Older |
| TSD-8 | INFO | 2273 | By reading: in the no-boundary path `mark_running` is outside the `try`; an unclaimed call whose durable `RUNNING` write persists and raises reports `NOT_STARTED` and leaves the external-operation record open. No handler ran. | Older code; the certainty is this delta's |
| TSD-2 | INFO | 1603-1617 | Unchanged from the previous record. | Older |

No finding blocks acceptance.

## 8. Commands and results

All `uv run --no-sync pytest -p no:xdist -q`; 10.9 GB free at start.

| Run | Result |
| --- | --- |
| The section 7 set of the previous record (252) plus the new file (35), both COMPAT-X fixture tests, and the three earlier probe files, one run | 341 passed |
| Earlier probes rerun with output | All pass. Changed: the two keyed pre-submit probes now give `NOT_STARTED` / `COMPLETED` / replayed failure (was `UNCERTAIN` / refused), the intended change. Queued-never-ran stays `UNCERTAIN` |
| New probes, `.tmp/session/s5-34-tsfd/test_tsfd_probes.py` (not committed) | 14 passed; repeated against the `c82145cd8e` invoker |
| Mutations, `.tmp/session/s5-34-tsfd/mutate.py`, over the 287 invoker tests | 20 caught, 1 survived (site 1483) |
| First-review mutations M1, M2, M6, M9-M12, `.tmp/session/s5-34-ts/mutate.py` | 7 caught |

Every mutation was temporary. The product file was restored after each one and the tree was clean apart from this report.

## 9. Not run

- Redis idempotency store, live infrastructure, broad suites, gate profiles, CI, `prepush`.
- Sanctioned redrive after an early failure (question 3 rests on reading the store).
- Tool gateways and other callers of the invoker. The external-operation build and wiring faults were injected, not produced by a real store or resolver.
