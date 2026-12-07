# ARCH-FREEZE close plan (W3 -> CLOSED)

Mandate: governance/mandates/M-002.yaml
Canonical spec: docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md (sections 5-10). This file only tracks execution order.
Snapshot 2026-12-06: `development` @ f708701c6; `--pre-g2` fails on FRZ-BND-06 red-first evidence (EVIDENCE_MISSING); no ladder SHA set.

## W3 product remainder (roadmap 5.1)
- [x] Refresh OP-B state: settle FRZ-BND-06 red-first evidence (T-IGX-043-J), re-run `--pre-g2`
  - 2026-12-07 @ 8cde53913: `--pre-g2` exit 0, RED_FIRST_EVIDENCE=COMPLETE. 043-J part 2 stays a product item (W3 chain below).
- [x] 12 OP-B rows RED_AT_PREFIX with complete evidence (043-A, 051-H, 043-J, 051-G, 051-F, 078-D)
  - Same run: PRE_G2_OP_B_SETTLEMENT=PASS.
- [!] Trust/supply/tenant chain: 043-C -> 043-N/043-F/051-C; 051-N -> 051-F -> 051-G -> 078-C; 051-A; 078-D - code in PRs #1003/#1008; review/merge blocked (bash guard session record path); 051-G baseline and 051-N Q-AB are Operator decisions
- [!] Known-red fixes KR-15..19, KR-24; absorbed scope dispositions - fixes in PR #1012 (T-IGX-183-A); KR-19 not reproduced (closure recommended); KR-15 owner T-B7-CMP-REVAL, not re-confirmed; strict scenario seam and spine budget need Operator decisions

## Checkpoint 2026-12-07
- Operator chose A: a separate Execution Environment session fixes the session-record lookup in the guard. Do not touch the hook or M-002; keep review verdicts and open PRs (record PASS after the fix). #1007 verdict PASS @ a8c98a0f8.
- 046-G/TYP-MEASURE done: PR #1009 (051-G measured Any=138, object=358, above pins; Operator).
- 051-A: PR #1013 closes a real default-tenant fail-open on the LKW run route (queued for review). In flight: same default in three other apps (branch igx/t-igx-051-a-defaults).
- 043-J gates: PR #1014 (stacks on #1010; tools suite: no new failures vs base). Open for Operator: NT-PRD-08-2 history-admission contract (recommended: own plan) and test_wf_fail_closed (recommended: drop from plan 4.2).
- Open PRs: #1000 (043-I), #1001 (043-M), #1002 (046-H), #1003 (051-C), #1004 (182-A, 5.2 nodes), #1007 (181-A, CI), #1008 (051-F).
- Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97 (reviews all of them). Operator merge expected: #1002, #1004, #1007.
- Headless `review-run` unusable: `claude` CLI not logged in.
- Operator items so far: S9 constructor list, S10 classifier (046-H); EX-D5-03 binding; EX-L-13 bridged LLM_CALL semantics; platform_proofs outside M-002 (EX-L-01/11); H18/H19/H34, PT-D06 H04, PT-R03 owners; OD-AF-17; 051-G baseline; 051-N Q-AB-02/04/06/07.
- Pre-existing reds: persistence dependency, uaep.py gate path and celery collection error fixed in PR #1012 (head 4993031c6, queued for review). Open: strict scenario (recommended: optional memory_admission_evidence parameter on the scenario builder; alternative: disable org memory in test); spine budget 59>58 (recommended: move member to DOMAIN_SIGNAL).
- Guard fix on development (#1011, 294cd8f7c): reviews recorded. PASS: #1001-#1004, #1007, #1010, #1012 (#1014 PASS, unrecorded until retargeted to development after #1010). Later recorded PASS: #1000 (383/384; one test timed out after 25 min), #1008 (D5-R002 back to OPEN, needs admission-point decision), #1009, #1013; all reviewed PRs except #1014 now have a recorded PASS, none merged. #1000 awaiting one test. Merge NOT requested: the auto-mode classifier denied the merge request to the reviewer (2026-12-07); awaiting Operator decision for #1000, #1001, #1003, #1010, #1012; Operator merges #1002, #1004, #1007.
- Operator asked for a merge of all open ARCH-FREEZE PRs: session local_3929cdf0-c485-48f5-b120-4db6cd822ddb (Sonnet) is merging #1000-#1004, #1007-#1010, #1012-#1014. #1017 (T-IGX-184-A tenant defaults), opened afterwards, is in review and not in that merge. Still defaulting tenant: _shared/checkpoint_introspection_routes.py:29, adaptive_wiring.py:53.
- Checkpoint after merge: development @ 373d175fe; merged #1000, #1001, #1003, #1008, #1009, #1010, #1012, #1013. Operator merges: #1007, #1002, #1004 (guard C8). #1014 retargeted, ticket conflict being resolved (agent a57b6ceac9525061f), then re-review and merge by a non-implementer session. #1017 PASS recorded, not merged (outside the merge instruction). `--pre-g2` at 373d175fe: exit 0, OP-B settlement PASS, red-first COMPLETE. #1014 PASS recorded (head dfce0fd55), waiting for CI; ask local_3929cdf0-c485-48f5-b120-4db6cd822ddb to merge once green.
- Operator: merge everything agents can merge. af-merge asked to merge #1014, #1017 and review+merge #1019 (T-IGX-186-A checkpoint routes; adaptive_wiring default unreachable, kept). Residual: shared harness API key with no authenticated tenant can name any tenant.
- development @ 3278568fd: #1014 and #1017 merged. #1019 PASS recorded (head 2748cc284), waiting for CI. Operator merges still pending: #1007, #1002, #1004.
- Operator 2026-12-07: continue the whole roadmap; decide technical points from contracts; one batched decision packet; no M-000 bypass.
- development @ b1444283e: #1007, #1002, #1004, #1020 merged; `--pre-g2` exit 0 (OP-B PASS, red-first COMPLETE). #1019 merge requested from af-merge.
- In flight: T-IGX-188-A (spine budget, strict scenario, EX-L-13; agent abcb79dfeec44d12a), 189-A (D5-R002; aa873a843c25c2f25), 190-A (NT-PRD-08-2; af029b7d04dfadee9), 191-A (KR rows; a602a600a99284130), re-accounting (a09ebbb12a4f12618). Packet: agent-env/plans/ARCH_FREEZE_DECISION_PACKET.md.

- Checkpoint: #1019 merged (26dcea239). 189-A done -> PR #1022 (D5-R002 stays OPEN, packet D12), review+merge asked from af-merge (local_3929cdf0-c485-48f5-b120-4db6cd822ddb). Also running: 192-A KR-03/04/07/20/23/26/27/28 (a6b4c8d3b00fa2da2), 193-A gate nodes (ac7888a22d5738f98), 194-A supply/retention (a77957d76d7b27ca4); reviewer local_2ef8efa0-5c17-470f-9748-ba78904f8b97 does quality_gate ticket reviews. Each finished PR: send to af-merge; add only real decisions to the packet. `ROADMAP_NEUTRALITY_PLAN.md` owns the stop guard (other session): do not take over. Survey worktree D:\Projekty\_wt\intergrax\af-survey (remove when done).
- Checkpoint 2: #1022, #1023 merged. #1025 PASS, Operator merge (C8). #1026 (188-A, budget 59) and #1028 (194-A) sent to af-merge. 195-A (EX-L-13 diagnostic signal; a60c68c748c778504) running; 191-A, 192-A running.
  - After 192-A lands, follow-up 051-B remainder: periodic retention sweep trigger + product caller of `produce_audit_evidence_artifact`; tool/skill wiring without catalog_bootstrap discovers without provenance (also registry_ops_wiring); RAG/memory groups unverified; fix baseline-red test_gr10_r12_r2_production_worker_durable_passes (NameError; needs artifact_store/artifact_audit); run full tests/unit/applications.
  - 195-A done (#1030, sent to af-merge). Open: call_recorded/adapter_returned (and core_llm with finish_reason) still bridge to llm_call with a payload the write guard rejects - follow-up.
  - 192-A done (#1031, sent to af-merge). Follow-ups after #1028/#1030/#1031 merge: classify trace_x model-call surfaces (KR-20, 7 gates); Tier-3 host passes the side-effect port to hosted strict lab agents explicitly (never allow default); 7 reds in test_agent_runtime_governance_wiring.py and unclosed context in test_runtime_context_agent_runtime_governance.py; harden_2a worker syntax error.
  - 197-A done (#1032). After merge: gate-tests dispatch run, then KR-01/02 status; new red test_storage_bootstrap_operator.py::test_secrets_not_in_evidence (needs INTERGRAX_QDRANT_TENANT_ID) needs a register row or a test-setup fix.
  - 191-A done (#1029). KR-15 open: 24 compat_x inventory drift reds; do ONE re-pin and classification after the last product change before G2.

## Open product steps (after merges of 2026-12-07)
Checkpoint 4: PRs open #1028, #1033 (4b2128cff, re-review), #1034 (FAIL, 203-A fixing sidecar/route identity), #1035 (review). Follow-up (pre-existing): Azure/Lakera guardrail request shapes wrong for live calls; needs vendor qualification, outside current mandate scope.
Checkpoint 3: development @ 162d58ab4. Running implementers: 198-A a83cac7b9ff19991d, 199-A ac0d0d6bf696b67d8, 200-A aa39f2e69137eb922, 201-A aa26b6f740215b6a7, 202-A ad0fa11fc05cc584b, 203-A a370eb6a5b8a9a300, 204-A a2e90817910050b0d. Each finished PR -> af-merge local_3929cdf0-c485-48f5-b120-4db6cd822ddb. Reviewer notes: session local_2ef8efa0-5c17-470f-9748-ba78904f8b97. Packet D1-D15 unanswered. Survey worktree D:\Projekty\_wt\intergrax\af-survey (remove when done). Operator chat in Polish.

- [!] #1028 (051-B supply/retention) reviewed and merged - waiting: reviewer session af-merge
- [!] 198-A (043-C fail closed), 199-A (CLOSED-WORLD), 200-A (AC3 e2e, 051-I), 201-A (governance wiring reds) - PRs merged - waiting: implementer agents
- [!] 051-B remainder - waiting: merge of #1028 (same files)
- [!] Open PRs #1028/#1033/#1035/#1036(Operator)/#1038/#1039 merge queue; verify research_application/host/factory.py continuation store under strict composition (unverified, from 200-A) - waiting: af-merge, then check with 205-A results
- [!] Baseline reds seen, untriaged: ~94 neighbouring Tier-3 host tests (201-A), 86+5 LKW operation tests (203-A) - waiting: 205-A classification, then own ticket
- [!] trace_x model-call surface classification (KR-20) - waiting: implementer 202-A
- [!] call_recorded/adapter_returned llm_call payload follow-up - waiting: implementer 202-A
- [!] CI dispatch run 47804319051 completed red (5 jobs); triage + fixes + KR-01/02 status - waiting: implementer 205-A
- [!] EX-D7-03 (203-A), 051-A TEN-10 (204-A) - waiting: implementer agents
- [!] 076-A partials - waiting: 203-A and #1028 (shared files)
  - Scoping: 077-* nothing to implement (only stale lifecycle text); 043-J E2/ratification and 051-H need Operator/audit, no product package; EX-D5-03 Operator (D10); EX-L-01/11 outside M-002 (platform_proofs/). D5-R002/EX-L-13 already handled (#1022, #1030, 202-A).
- [!] KR-15 compat_x re-pin and classification (last product change), then `--pre-g2` - waiting: the product PRs above

## W1/W2 residual node dispositions (5.2)
- [x] 68 coverage rows carry a recorded disposition
  - ARCH_FREEZE_NODE_LEDGER.md "S1.6c node dispositions": 68/68 (33 LANDED/34 RESIDUAL/1 VOID; 36/31/1 once #1004 merges). Row claims not re-verified; PT-Q02 row may be stale.
## Pre-G2 repository deliverables (5.3)
- [!] 052-I, K3 guard, 053-H/I Part A, 052-B, 052-E, OD-AF-17 allowlist, PT-C01 engine, 046-H - landed except 046-H (PR #1002 awaits Operator merge) and OD-AF-17 (Operator decision)
## G2 and qualification chain (5.4-5.9)
- [!] G2 -> PT-Q02 (independent) -> PT-Q03/RB-2 (OD-AF-12) -> R -> FCS (Operator)
- [!] 5.5b ruleset activations PT-S01..S06 (human-only GitHub settings)
- [!] W5, W6 (M3, OD-AF-14), W7 independent audits, W8 admission (OD-ARCH-FREEZE-01)
