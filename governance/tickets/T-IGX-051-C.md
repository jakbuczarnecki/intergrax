# T-IGX-051-C — ARCH-FREEZE remediation T-AF2-RW-TRUST (trust boundary wave)

## Scope

Delivery ticket for **T-AF2-RW-TRUST** / WP-12 W3 trust-boundary remediation on the `development` tor. Master-plan mapping: `llm/messages.py`, `graph_assembly.py`, `context/provider_lifecycle.py`, `context/planner.py` and related consumers.

Residuals routed here (MEP-AF2 v2.1, PDC table A): **EX-D2-01**, **EX-D2-02**, **EX-D2-05**, **EX-D2-07**, **EX-L-05**, **PDC-D2-R004** (RAG red root cause where product-bound).

Design goals: trust classes for model messages (untrusted content must not reach `role=system`), most-restrictive egress default, orphan `tool_call_id` fail-closed in STRICT, planner ledger sizing fidelity (**EX-D2-05**).

Write set is **disjoint** from PT-FC3 embedding/vector paths and from PT-WF harness evaluation paths (no planned edit of `harness_host_runtime.py` in this ticket).

Train reference: parallel implementation on `af2/pt-fc3` / PR train is allowed; do not merge `arch-freeze/rw-train` without operator mandate.

Scaffold only — no product commits, no PASS claim.

## Plan digest

Plan digest: 7faa2dd3138a973c8cdf2ab2066b08c3f6e2885e09d07e8043a9150dd6e45cf6

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-051-C.md`](plans/PLAN_T-IGX-051-C.md).

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), operator chat of the orchestrator session
local_677dfc06-8ec9-4a71-a17d-f35afc619088. The recording session did not see that chat; the words below are as relayed
by that session.

Operator decision (verbatim Polish "delegacja dla 051-C A1 wg rekomendacji"; English rendering "delegation for 051-C A1
as recommended"). The orchestrator session reports that the recommendation was a per-ticket signing delegation for the
digest below, modelled on T-IGX-046-H (`5eaaeb28d`).

Plan digest covered: 0e0caa58f78e608aa43ebda527ddb09e6c5da89fd6e93fd3c94da1854944bf3e

Review: DELTA_OK for this digest (independent reviewer subagent of the orchestrator session, not an author). The digest
covers the whole plan file: the base text (digest `af8e2e20ada830732461aea77daf9de6826ac804255cfa3a6a6a6b49012672c3`
before the fold-in) and amendment A1.

Designated session: a fresh, independent signing session started after the commit that adds this section. Scope: record
the Operator's approval of the exact plan digest above for T-IGX-051-C only, in the `Approved` section of this ticket, on
branch `af-w1-051c`, for work that targets `development`. The earlier approval in the `Approved` section
(2026-11-21, OD-AF-AUTO-03) does not cover this digest. It rests on this section, not on record 2. Expires upon recording
this decision. Assurance: `process_enforced`.

Recorded by session: local_7346d2d7-b129-4946-8aed-89d5c6ba2104 (not the designated signing session).

## Operator signing delegation (amendment A2)

Commission date: 2026-12-04 (Europe/Warsaw), operator chat of the orchestrator session
local_677dfc06-8ec9-4a71-a17d-f35afc619088. The recording session did not see that chat; the words below are as relayed
by that session.

Operator decision (verbatim Polish "Tak, deleguję"; English rendering "Yes, I delegate"), in answer to the question
"Czy udzielasz delegacji na podpis 051-C A2 (digest 7faa2dd3…) według rekomendacji?" (English rendering: "Do you
delegate the signing of 051-C A2 (digest 7faa2dd3…) as recommended?"). Separate answers to Q-A2-01..04 are not
recorded here.

Delegated ticket and amendment: T-IGX-051-C, amendment A2.

Plan digest covered: 7faa2dd3138a973c8cdf2ab2066b08c3f6e2885e09d07e8043a9150dd6e45cf6

Review: review 12 PASS_WITH_FINDINGS, then DELTA_OK for this digest (independent reviewer subagent of the orchestrator
session, not an author). The digest covers the whole plan file: base text, amendment A1 and amendment A2.

Designated session: a fresh, independent signing session started after the commit that adds this section. Scope: record
the Operator's approval of the exact plan digest above for T-IGX-051-C only, in the `Approved` section of this ticket, on
branch `af-w1-051c-a2`, for work that targets `development`. Earlier approvals in the `Approved` section do not cover
this digest; the signing session keeps them as history notes so that exactly one approval line remains. This approval
rests on this section only. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_7346d2d7-b129-4946-8aed-89d5c6ba2104 (not the designated signing session).

Implementer session: local_404d96d2-73f6-4447-ad49-2110b7c8bb55

## Approved

Approved: operator-delegate @ 2026-12-04T15:26:50+01:00
Delegation: governance/tickets/T-IGX-051-C.md@b12f67cd2c67183400b79a0718947effa5e65889
Delegate session: local_ab8c245d-7387-4103-88c0-669202a2601a

R-2 attestation supplied by the designated session (local_ab8c245d-7387-4103-88c0-669202a2601a):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

This approval covers plan digest `7faa2dd3138a973c8cdf2ab2066b08c3f6e2885e09d07e8043a9150dd6e45cf6`.

Clerical correction: commit `ef3c58f6a` carried a mistyped digest value in the sentence above; the commit that adds this note corrects it.

### Approval history (superseded; neither entry covers the current digest)

- Operator approval recorded at 2026-11-21T12:00:00+01:00. Approval source: OD-AF-AUTO-03 (autonomy session 2026-11-21); digest verified against canonical plan file.
- Operator-delegate approval (amendment A1) recorded at 2026-12-04T13:44:30+01:00. Delegation record: `governance/tickets/T-IGX-051-C.md@5c83e8b9de1782b96fd5ee2beae790497df2a32f`. Delegate session of that approval: `local_4addce18-e6d1-42d5-974d-95eac8ff9afc`. R-2 attestation supplied by the designated session (local_4addce18-e6d1-42d5-974d-95eac8ff9afc):

  > I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.



## Test contract

Defined in the plan (injection fixtures, STRICT negative tests, regression nodes). Not run at scaffold time.

## Out of scope

TENANT **051-A**, GATES **051-F**, SUPPLY **051-B/N**, merge to `rw-train`, FRZ promotion, FCS.

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-1 T-IGX-051-C. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `af8e2e20ada830732461aea77daf9de6826ac804255cfa3a6a6a6b49012672c3`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Lifecycle state

in_progress

P-R0-6: trust slice green; **not closed**

§7 fala 5A slice 3+: `NT-TRUST-06` **1 passed**, tenant-scope **11 passed**, §7.2 **64 passed** @ `dc083f6ea`; all `NT-TRUST-01`..`06` green; fala 5 close @ `e61e5136a`: trust+RAG **80 passed**, FC-3 bundle **260 passed**, 3 skipped — plan §7.2

## AF-W3-BATCH-15-19 — trust qualification and exact limits (2026-11-28)

Actual executor: Codex; the Operator granted a session-scoped exception for this batch's ticket-scoped commits and push. Write set: this checkpoint only; no new TRUST mechanism or plan change.

Approval-integrity residual: the canonical plan currently hashes, with `scripts/governance/plan_digest.py`, to **`af8e2e20ada830732461aea77daf9de6826ac804255cfa3a6a6a6b49012672c3`**, whereas this ticket and the mandate name **`c91d7ca4c3d970908b9bb4c76a88213175accb880a61f5bc8248fd3a08dfa1c9`**. Commit `93a425016e0146e37773228175cedb4b6cf23684` added the fala-5-close regression row and replay wording to the plan. The stored digest/approval are preserved; this checkpoint does not silently approve a different digest. The register labels historical OD-AF-AUTO-03 superseded; the current batch mandate directly authorizes the specified qualification, without creating a new implementation approval.

| Goal / control | Actual assertion and bounded disposition |
|---|---|
| EX-D2-01 / NT-TRUST-01 | `test_nt_trust_01_rag_fragment_uses_context_prefix` explicitly expects `role == "system"`, an intact injection string, a `[context:rag:` prefix and structured-transport detection **False**. It proves tagging, not isolation of untrusted text from system authority |
| EX-D2-01 / NT-TRUST-02 | `test_structured_transport_detection` detects plain system content as requiring structured transport; transport selection alone is not an authority-separation mechanism |
| EX-D2-02 / NT-TRUST-03 | `test_formatter_emits_source_tagged_blocks` expects `role == "system"`, `workspace` and the original payload. It does not assert a restrictive egress policy. Complete restrictive-egress evidence remains absent from this control |
| EX-D2-07 / NT-TRUST-04 | `test_nt_trust_04_whitespace_tool_call_id_rejected` rejects a whitespace-only id with `invalid model input message tool_call_id`; it does not demonstrate refusal of a non-empty unmatched correlation id |
| EX-D2-05 / NT-TRUST-05 | `test_nt_trust_05_planner_ledger_includes_tool_payload_tokens` includes the tool body in the grouped token estimate; this is the concrete planner-ledger witness |
| EX-L-05 / D2-R004 / NT-TRUST-06 | `test_resolve_tenant_scoped_vectorstore_fails_closed_without_tenant` expects `None` and no `tenant_vectorstore_managers` cache entry; this is a missing-tenant authority witness |

`intergrax/context/formatter.py` confirms the tagged system-message behavior. Broader trust-authority isolation, restrictive egress and non-empty orphan-correlation refusal remain unresolved evidence/design obligations for the existing architecture authority, not new implementation scope inferred here. Lifecycle remains **in_progress**. Historical 80-test and 260-test reports remain historical; the 260 green FC3 tests are not blanket-replayed. Current execution results are recorded additively below. No RB2, OP-B settlement, independent PASS or FRZ promotion.

Current canonical four-file qualification: **80 passed** (3 in `test_trust_fail_closed.py`, 2 in `test_context_formatter.py`, 59 in `test_messages.py`, 16 in `test_rag_scope.py`). All NT-TRUST-01..06 controls pass their actual assertions. Execution SHA `a10324df78fa0b0749c35c03f3e7f7404560001c`; end SHA `57e8bf769a53c2858b49a48702103c0855625f67`. Shared batch `.tmp/session/codex/af-w3-15-19/ptwf-trust-g02/pytest.log`, SHA256 `e475a385fedec95bc97df9abeb1bf8a2a0c4aba15a9cfd1b6395c301b6134ccb`, has **15 failed, 92 passed**, exit **1**; all 15 failures belong to PT-WF residual nodes, not these 80 TRUST nodes. Per-node JUnit: `ptwf-trust-g02/results.xml`.

The 19 nodes shared with the historical PT-WF app/other slice are replayed solely for TASK-10's mandatory current TRUST inventory; the other 61 TRUST nodes were outside that earlier slice. No duplicate current-batch execution of a TRUST node and no blanket FC3 replay. Passing these controls does not discharge the broader limitations above or repair the approval digest; lifecycle stays **in_progress**.

## Amendment A1 — implementation record (2026-12-04)

Branch `af-impl-051c`, cut from `af-w1-051c` at `92370b20c` (pre-change commit). Executes plan §8 (digest `0e0caa58f78e608aa43ebda527ddb09e6c5da89fd6e93fd3c94da1854944bf3e`). No closure, PASS, G2 or FRZ claim; lifecycle stays **in_progress**.

### Bindings as built

- **A1-1:** `HOST_AUTHORITY_SOURCES` = `SYSTEM_INSTRUCTIONS`, `POLICY_OVERLAY`; only these become `role="system"`. `is_host_bound_provider` = `origin == "builtin"` and provider id bound to `SYSTEM_CONTEXT`; `canonicalize_fragment` refuses otherwise (`host-authority source`). A preceding `user` context block is flattenable.
- **A1-2:** class default `RESTRICTED`; egress ceiling unchanged (`INTERNAL`).
- **A1-3:** `validate_tool_call_correlation` raises `UnmatchedToolCallIdError` (`unmatched tool_call_id`) on every merge return path, in every posture.
- Choices made inside the write set: the UCL synthetic summary is now a `user` block `[context:session_history:<id>]`; `merge_iterative_tool_feedback_messages` places user context blocks before the last non-context user turn, else appends.

### Producer sensitivity

| Producer | Value | Reason |
|---|---|---|
| `source_fragments._fragment` | INTERNAL | built-in host-supplied tenant data; status quo egress |
| `session_history.fragments_from_session_history_snapshot` | INTERNAL | same |
| `providers/legacy_bridge._fragment` | INTERNAL | same |
| `providers/session_semantic_recall` | INTERNAL | same |
| `providers/workspace` | INTERNAL | same |
| `fragment_bridge.fragment_from_candidate` | INTERNAL | same |
| `artifacts/context_reference.reference_fragment` | INTERNAL | bounded reference to a host artifact |
| `ucl_orchestration` synthetic summary | INTERNAL | derived from session history |
| `codebase_engine` | propagated | keeps the input fragment class |
| `scaffold/new_context_bundle` template | RESTRICTED | a new author must classify explicitly |

`context_engine.py` and the three `token_optimization` product files needed no change (the latter use their own fragment type without `sensitivity`).

### Pinned assertions inverted and test adaptations

- `test_trust_fail_closed.py:53` old `role == "system"`, new line 53 `role == "user"` (NT-TRUST-01).
- `test_context_formatter.py:60` old `"system"`, new line 59 `"user"` (NT-TRUST-03).
- `test_session_history_provider.py:426` old `"system"`, new line 427 `"user"`.
- NT-TRUST-02: `user` context-block cases added; existing expectations unchanged.
- Test providers emitting `SYSTEM_INSTRUCTIONS` are now host-bound (`builtin.system_instructions`, `origin="builtin"`): `ce_02` q7/q8 providers (old ids `test.mandatory_websearch_optional`, `test.mandatory_optional`) and `pdc_x/d2` `test.r007`, `test.r014m`. `FragmentProvider` gained an `origin` argument.
- Linked tool-output tests now supply the preceding assistant tool call; other edits only declare `sensitivity`. Import order/unused imports were tidied in touched test files.

### Limits and observations

- History messages stored with `role="system"` are replayed unchanged (Q-TRU-01 default).
- Host binding relies on `origin` plus provider id; `registry.add_provider(origin=...)` can override the origin (§8.8 stays unverified beyond this).
- A history user message that literally starts with `[context:` is treated as flattenable.
- `reference_fragment` as shipped uses the synthetic `tool_call_id` `artifact-ref:<artifact_id>`, which never matches an assistant call and is now refused; no product caller was found.
- **Outside the write set (needs a further amendment):** `runtime/nexus/context/context_compiler.py` (about lines 162-172) keeps only system messages and the last user message when `include_session_history=False`, so user-role context blocks such as RAG are dropped silently (static reading, no failing test observed).
- Verification follows plan §8.5 (`-o cache_dir=<scratch>`, without `-p no:cacheprovider`).
- Write-set overlap with `af-w1-051a` (`d52af82fe`, diff against `development`): none; it touches `applications/_shared` wiring, `tools/providers/{storage,workspace}/service.py`, its ticket/plan and tests.

### Verification results

Local, untracked proof logs under `.tmp/proof/051c-a1/` in the implementation worktree.

| Run | Result | SHA256 |
|---|---|---|
| Command 1 at `92370b20c` (`red_92370b20c.log`) | 13 failed (assertions), 3 passed (controls) | `3fb6ba0b18208bdd211d3fb78bf20717b842f9332f611f4653a9a038530c70de` |
| Command 1 after change (`green2.log`) | 16 passed | `efb6628cfb260c9a4989e5374aac0c7af6dc0f3d9c0f2ce44ad564bfccd9508b` |
| Command 2 at `92370b20c` (`baseline_92370b20c.log`) | 41 failed, 3074 passed, 4 skipped | `f7570e70d607fed0ca099198437431ef2f12d8d68e7d820a2cac0f185a2cd3e1` |
| Command 2 after change (`after2.log`) | 29 failed, 3086 passed, 4 skipped | `751657a90a0507797eeb820c8ceccddfe6b570215780aa0a17a399e56ddae477` |

Comparison by node id and summary message: 28 reds are identical to baseline (pre-existing: `pdc_x/d8` 16, `trace_x` 9, `token_optimization` 3). The 13 red-first nodes turned green. **One new red, expected, not fixable inside §8.4:** `tests/unit/runtime/nexus/context/test_mem_xint4_single_context_composition.py::test_custom_recording_context_engine_used_by_ce_tool_loop` (`unmatched tool_call_id: 'tc-1'`).

Outside command 2, three nodes of `tests/qualification/pdc_x/xd/test_xd_09_artifacts_context.py` fail after the change with the A1-3 refusal (`artifact-ref:...`, `call-0`): `test_xd09_reference_as_shipped_reaches_the_engine_output`, `test_xd09_spilled_output_reference_survives_engine_compaction_and_resolves`, `test_xd09_evidence_artifact_survives_compaction_and_cannot_be_deleted`. That file was not run at the pre-change commit.

Open for a further amendment: `context_compiler.py`, the two test files above, and the synthetic `artifact-ref:` correlation of `reference_fragment`.

### Formatting commit and final replay

The pre-commit gate lints and format-checks whole staged files, and the touched files carried older debt. Commit `689c5d57e` is mechanical only (safe ruff fixes, ruff format, `noqa` on UP042/E731) on 17 existing files of the §8.4 write set; the amendment sits on top of it. The line numbers of inverted assertions above refer to the amendment commit. The three red-first node files were not changed by formatting.

| Run (after formatting) | Result | SHA256 |
|---|---|---|
| Command 1 (`green3.log`) | 16 passed | `728564fee2c15d4cd3ebbe5aa2d6d8809b31d80c518dbfb6365f73425f1d87f9` |
| Command 2 (`after3.log`) | 29 failed, 3086 passed, 4 skipped; failure lines identical to `after2.log` | `1f684c902f9ef03111d03b3d9394ffdb8cdc5570b07bb8a7c7e6318410efdb3a` |

## Amendment A2 — implementation record (2026-12-04)

Branch `af-w1-051c-a2`; pre-change commit `ff4eed16d` (product unchanged). Executes amendment A2 of the plan (digest `7faa2dd3138a973c8cdf2ab2066b08c3f6e2885e09d07e8043a9150dd6e45cf6`). No closure, PASS, G2 or FRZ claim; lifecycle stays `in_progress`.

### Bindings as built

- **A2-1:** with `include_session_history=False`, `ContextCompiler.compile` keeps system messages, the last user message, messages whose provider identity source is not `SESSION_HISTORY`, and for every kept tool message the announcing assistant message with all of its tool answers; the result passes `validate_tool_call_correlation`. Selection uses typed identity and call ids only.
- **A2-2:** `reference_fragment` requires the keyword `tool_call_id`; a blank value raises `ValueError` naming `tool_call_id`. The synthetic `artifact-ref:<artifact_id>` link is gone.
- **A2-3:** fixtures follow the product loop shape (assistant tool call before the tool answer).

### Test adaptations

- `test_mem_xint4_single_context_composition.py`: the assistant message announcing `tc-1` is added; assertions unchanged.
- `test_xd_09_artifacts_context.py` and `test_xd09_spill_and_context_reference.py`: callers name a `tool_call_id` and the matching answered call ids; assertions unchanged.
- `test_p6r_d8_composition.py`: line 60 adds `tool_call_id="call-1"`. Old lines 77-80, `test_the_default_call_link_is_stable_per_artifact` (`assert first.metadata["tool_call_id"] == second.metadata["tool_call_id"]`), are replaced by lines 77-79, `test_a_reference_without_a_call_id_is_refused` (`pytest.raises(TypeError, match="tool_call_id")`), because the pinned default no longer exists.
- Lifecycle state line split so that strict `verify_ticket_approvals --ticket` reads it (1 checked, 0 failed).
- Commit `c038a09de` is a mechanical ruff import sort in the mem_xint4 test.

### Verification results

Local, untracked proof logs under `.tmp/proof/051c-a2/` in the implementation worktree.

| Run | Result | SHA256 |
|---|---|---|
| New nodes at `ff4eed16d` (`nodes.red.log`) | 5 failed (assertions), 3 passed (controls) | `3d1b63f209de4f5b7fe4669bea43e4b856035882804b7e10bb3802f0194ed947` |
| New and adapted nodes after change (`nodes.log`) | 24 passed | `2ae1def676a568d2101541aea383d098f83595cd47be4e155bcc6bc7093edae6` |
| Regression at `ff4eed16d` (`regression.baseline.log`) | 305 failed, 5933 passed, 10 skipped, 1 xfailed, 21 errors | `c2c9a10870eacf41c1013c98d8f684e7a6da475c73980cdae620d3488b4c7aaa` |
| After change, context/llm subset (`reg-ctx.log`) | 3 failed, 2184 passed | `3aaf03e96689b91f3887df3ab90795ed039c5b2c29f8d2ef3c39dc1b1309eccb` |
| After change, qualification/integration subset (`reg-qual.log`) | 25 failed, 926 passed, 4 skipped | `3889099e46dd2e0d30d69b327cf05488064d11eeef6211310b86c0f4d90cff3f` |
| After change, applications subset (`reg-apps.log`) | 273 failed, 2835 passed, 6 skipped, 1 xfailed, 21 errors | `7848df303cd6f35cd7b152c0206389557e38bb7b15261d3a6ab111d22571be3f` |

Comparison by node id and the first 170 characters of the summary line: 322 reds after against 326 at the pre-change commit; none is new and none changed its message. The four now green are `test_custom_recording_context_engine_used_by_ce_tool_loop` and three `test_xd_09_artifacts_context.py` nodes. The remaining reds are pre-existing and outside this write set.

### Deviations and limits

- `--continue-on-collection-errors` was added to the regression command: 21 files under `tests/unit/applications` fail to collect with `ModuleNotFoundError: fastmcp`, before and after.
- The post-change regression ran as three subsets under separate pytest slots and cache directories; the baseline ran as one process.
- The baseline pytest process did not exit after printing its summary and was stopped by hand; the summary in the log is complete.
- The regression runs above were taken on the branch base (`92370b20c` merge-base). The branch was not rebased: rewriting `b12f67cd2` would break the signed `Delegation:` reference.
- Targeted check on current `development` (`2f37d6b72`), on a scratch export of the clean `git merge-tree` result with `58e239984` (tree `66194ec87`): the six node files gave 37 passed, 5 failed (`merged.nodes.log`, SHA256 `398cb54509d53bcba368ebeee3758c83e2d7eef1f78b667203c9b4ade07bfda6`); the 5 are pre-existing `run_mismatch` reds of `test_xd09_spill_and_context_reference.py`. With the two A2 product files reverted to `ff4eed16d` in that export, five of those files (without the spill file) gave 6 failed, 26 passed (`merged.red.log`, SHA256 `8adca581f29cf7020a180d2b6a28606534ae1dfe8720029bc8e4d2bfea4e2424`): the three history-excluded nodes, both reference refusal params and the p6r refusal node.
- Amendment A1 (`af03e9aaa`) is not on `development`; this branch carries A1 and A2 together.
