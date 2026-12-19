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
- [!] 051-B remainder (#1028, #1033 merged) - waiting: implementer 208-A; #1042 waiting: Operator merge (squash); #1035, #1043, #1047 merged; #1037 waiting: line-number resync implementer then af-merge
- [!] Open PRs #1028/#1033/#1035/#1036(Operator)/#1038/#1039 merge queue; verify research_application/host/factory.py continuation store under strict composition (unverified, from 200-A) - waiting: af-merge, then check with 205-A results
- [!] Baseline reds seen, untriaged: ~94 neighbouring Tier-3 host tests (201-A), 86+5 LKW operation tests (203-A) - waiting: 205-A classification, then own ticket
- [!] trace_x model-call surface classification (KR-20) - waiting: implementer 202-A
- [!] call_recorded/adapter_returned llm_call payload follow-up - waiting: implementer 202-A
- [x] CI run 47804319051 triaged, fixable reds in PR #1042 (205-A); diag-final = KR-06; KR-01/02 collection OK, proof only at M3 SHA
- [!] Remaining governance-tier gates + doctor --ci: PR #1049 (207-A, stacked on #1042, review local_2ef8efa0); gate-tests test bodies unmeasured -> one new full CI dispatch after merges - waiting: reviewer, Operator merge of #1042
- [!] Still red after 207-A: no_getattr (478 report lines; part under protected scripts/governance/igx_gov needs Operator), ci_gate_test_purity (tier installs only dev-ci), doctor --ci sub-gates, external_contractor typed-run smoke -> follow-up package - waiting: a running implementer to free a slot (after 210/211/212)
- [!] EX-D7-03 (203-A), 051-A TEN-10 (204-A) - waiting: implementer agents
- [!] 076-A: A3/B4/D5 in PR #1047 (review: local_2ef8efa0). Next package after 208-A (shared files): F3, B7, Weaviate injected store, prompt@N bind, strict MCP harness_auth=None, B4 residual/UNCERTAIN wake - waiting: implementer 208-A
  - Scoping: 077-* nothing to implement (only stale lifecycle text); 043-J E2/ratification and 051-H need Operator/audit, no product package; EX-D5-03 Operator (D10); EX-L-01/11 outside M-002 (platform_proofs/). D5-R002/EX-L-13 already handled (#1022, #1030, 202-A).
- [!] KR-15 compat_x re-pin and classification (last product change), then `--pre-g2` - waiting: the product PRs above

Checkpoint 5 (Operator directive "toward G2"): development @ 2f24e3782 (#1034, #1036, #1038, #1039 merged). Open #1028/#1033/#1042 (reviewer local_2ef8efa0), #1035/#1037 (af-merge local_3929cdf0). Implementers: 206-A a5371b2d610707bcc, 207-A af7d2083afe6f798c. #1036 was squashed although ticket says History: preserve (orchestrator gave a wrong command) - report, no history rewrite. Do not modify Execution Environment; no roadmap scope extension.

- [x] Decision packet refresh vs development: split G2-blocking / needs analysis / later; full recommendations D10, D12, D13, D14 (prefer delivering functionality); freeze impact on parallel campaigns
- [!] D12 loader + D14 construction gate: PR #1051 (211-A) - waiting: reviewer local_2ef8efa0
- [x] 051-B remainder PR #1050 (210-A) merged. Limit: no shipped application passes sweep tenant ids, beat tick unverified
- [x] Acceptance check: GCA activation NOT required (Q-AB-07 fail-closed; EX-D1-02 closure is for the independent audit); 051-B retention composition REQUIRED (EX-D8-01)
- [!] T-IGX-218-A: retention sweep composed in Legal queue worker, PR #1067 - waiting: reviewer. Limits: strict Legal host cannot start from repo config; no Legal path writes ordinary artifacts to that store; EX-D8-01 row unchanged (ticket ids: next free 220, check open PRs; other sessions use 23x)
- [!] No-answer items before G2: PR #1056 (214-A) - waiting: reviewer local_2ef8efa0
- [!] Follow-up after #1056: GCA strict command cannot activate (compose trust admission if required); base reds prod_q 96, EBH-5 C 9, lifecycle launcher 6, predictive R4 1 to group by cause - waiting: #1056 review, 215-A (test slots)
- [!] 076-A remainder: PR #1062 (219-A, supersedes closed #1058; integration/dist_scale worker tests not run) merged; review record PR #1066 - waiting: CI. #1037, #1042, #1051, #1056, #1059 merged
- [!] #1049 (207-A) never reached development: republished as PR #1077 (T-IGX-260-A) - waiting: reviewer local_2ef8efa0
- [x] Post-merge reviews #1056, #1059 PASS (records in #1071); #1067 merged (2d119ca2d)
- [x] Record PRs #1071, #1066 merged
- [!] T-IGX-228-A (renumbered): trust/revocation check in GCA strict serving (EX-D1-02) - waiting: implementer aac0247258bd6e92a
- [!] D10 delivered as PR #1079 (T-IGX-223-A); D1+D2 uses T-IGX-222-A - waiting: reviewer local_2ef8efa0; EC fix PR #1076 in their review
- [!] Checkpoint: running agents 221/222 a347624e23ced336a (security flag checked: temporary A/B revert of the verifier, no tampering; before accepting, confirm the ENT allowlist edit is in its commit and have the reviewer check it), 224 a29c0850c451b46d2, 228 aac0247258bd6e92a, 226+207 a07f78414ff191dbd, 227 afe6eb705e8ed4904, unverified rows a090c767f10753034, #1079 tests aeb2e23a5fc5270d9; free ticket ids from 229; disk D: 20 GB after venv cleanup - waiting: agents
- [x] Operator 2026-12-07: D1=A, D2=A, D10=A (product semantics; no EE/merge-policy change). Rules: branches from development only; independent review BEFORE merge; report G2 criteria met/open
- [!] Full CI run 47858547126 on ce103ffa5 (shared baseline for regression comparisons) - waiting: CI
- [!] T-IGX-226-A: CI reds from run 47858547126 - wiring gates call moved script (e182e59fd); getattr full scan blocks governance-tier chain - waiting: implementer a07f78414ff191dbd
- [x] G2 account (ARCH_FREEZE_G2_ACCOUNT.md): 46 rows, MET 7 / OPEN 11 / IN FLIGHT 6 / UNVERIFIED 14 / OPERATOR 2 / AUDIT 6; decision packet updated (O1-O5); EC notified
- [!] Settle UNVERIFIED rows by runs - waiting: implementer; AUDIT rows - waiting: reviewer local_2ef8efa0
- [!] Retention on LKW host (account section 3), after 224-A - waiting: 224-A
- [!] EC strict-path fix #1087 + #1095 (stacked, warned) in their review; strict refusal on 5617c23b5 confirmed by EC; test_ebh_4_r1_nexus_encapsulation_gate red (EC fixing) - waiting: EC
- [!] T-IGX-227-A: 043-C provenance gap, PR #1085 - waiting: reviewer local_2ef8efa0
- [!] D1 PR #1086 (T-IGX-222-A), D2 measured 138/352/24 - waiting: reviewer (DP-60) and Operator (ceiling line, packet O6). 4 ebh_7 P03 tests red on development too: include in red triage
- [x] EC reply: PT-R02 fix owned by EC (PR to follow); #1074/#1021 independent, Nexus gate green only with both; prod_q repair is EC's. EC paths touch intergrax/, applications/, scripts/, tests; no pre-G2 promise (their reviews blocked: headless claude logged out)
- [!] #1016/#1021/#1074 on development; #1016 strict direct path reportedly refuses every run (unconfirmed) - G2 candidate must wait for EC fix PR. CI baseline ce103ffa5 predates these - waiting: EC owner
- [!] Before G2: send EC the open criteria list and notice (retention agreed: EC owns only the 4 pdc_x/d8 evidence-deletion tests; EX-D8-01 stays ours) - waiting: G2 account
- [!] EX-D8-01 stays OPEN: revisit retention on the LKW host after 217-A (strict Legal host needs non-repo config; no Legal artifact writer) - waiting: 217-A
- [!] development Regression gate red: test_pt_r02_eder_workflow (2) broken by #1052 (EC campaign, not ours) - waiting: Operator/EC owner
- [!] Checkpoint 6: LKW reds renumbered to T-IGX-215-A (aea6576a59e74234b); 214-A a70e72d11c3f83dca; Operator merges pending #1042, #1051 (squash, Ref body); #1049 after #1042; #1050/#1037 with af-merge; ids 212/213 taken by other sessions, next free 217 - waiting: implementers, reviewer, Operator
- [x] Red tests grouped by root cause, LKW set only (.tmp/session/af-reds/REDS_BY_ROOT_CAUSE.md)
- [!] LKW reds partial: PR #1059 (215-A, 333 -> 197 red) - waiting: reviewer local_2ef8efa0
- [!] T-IGX-224-A (renumbered, 217 taken by #1061): strict LKW host boot + remaining LKW clusters, from development - waiting: implementer a29c0850c451b46d2
- [!] Group the unmeasured reds (neighbouring Tier-3 host tests, compat_x, LKW with full extras) - waiting: 212-A, then the full CI dispatch
- [x] Closed-world strict certify on development @ 2f24e3782: exit 0, strict_pass true

## W1/W2 residual node dispositions (5.2)
- [x] 68 coverage rows carry a recorded disposition
  - ARCH_FREEZE_NODE_LEDGER.md "S1.6c node dispositions": 68/68 (33 LANDED/34 RESIDUAL/1 VOID; 36/31/1 once #1004 merges). Row claims not re-verified; PT-Q02 row may be stale.
## Pre-G2 repository deliverables (5.3)
- [!] 052-I, K3 guard, 053-H/I Part A, 052-B, 052-E, OD-AF-17 allowlist, PT-C01 engine, 046-H - landed except 046-H (PR #1002 awaits Operator merge) and OD-AF-17 (Operator decision)
## G2 and qualification chain (5.4-5.9)
- [!] G2 -> PT-Q02 (independent) -> PT-Q03/RB-2 (OD-AF-12) -> R -> FCS (Operator)
- [!] 5.5b ruleset activations PT-S01..S06 (human-only GitHub settings)
- [!] W5, W6 (M3, OD-AF-14), W7 independent audits, W8 admission (OD-ARCH-FREEZE-01)

- 224-A: PR #1105 partial (head c3f988c76), strict LKW host still does not boot. Orchestrator ruling: reference deploy persists roster snapshot + contract metadata (fail-closed kept); one continuation file per process only if no cross-process resume exists. Agent a29c0850c451b46d2 continues; review after boot works.

- Checkpoint 2026-12-07 ~18:45: G2 MET 13/46 (account file is current). Running agents: a29c0850c451b46d2 (224-A strict LKW, PR #1105), aac0247258bd6e92a (228-A GCA trust, no PR yet), af78f3b4a7955e92b (229-A stale inventories/fixtures: N-03, D-04, W-04). Finished and stopped: a07f, af81, a090. #1098 review PASS, Operator merge; EC strict fix is #1106. Reviewer local_2ef8efa0 owes W3 closure verdicts (needs >= 3 GB RAM). Give every test run a timeout; check agent test processes for 0 CPU before reporting "waiting". Unrun: PT-V02..V04; PT-V05 undefined; PT-V06 107 failed undispositioned; W-08, W-19, W-21 unverified.

- 224-A DONE: PR #1105 head a04815660, strict LKW host boots (DB server substituted; 29/29), side-effect authorization fixed; sent to reviewer after #1113. Next after merge: (1) retention composition on LKW host (G2 account section 3); (2) LKW reds ~136 (DecisionRequirementPolicy, intake dispatch); (3) HITL resume lacks a task checkpoint store - classify against G2; PR body of #1105 stale; #1115 overlaps two files.
- CHECKPOINT 2026-12-07 evening (Operator directive: matrix of 46 with owner/remaining, #1105, retention, ticket-governance, 5 unverified, 2 Operator actions, G2->CLOSED path, freeze proposal). Merged: #1113+record #1122, #1120, #1127 (record pending). In flight (this session): agent aa9d (merge development into #1105), agent T-300 red clusters, agent T-340 tenant residuals (330 collided with AHE #1124), analysis agent -> scratchpad `g2_analysis.md`. Reviewer local_2ef8efa0: #1127 post-merge record, new #1105 head, W3 audit rows. #1117/#1120 manifest overlap: no duplicate ids on development. RAM 2.8 GB: no second reviewer yet.
- Analysis done (scratchpad g2_analysis.md): #1105 needs Operator merge (conftest.py never_agent_mergeable). T-340-A: local commit 4ec9c42da in _wt/intergrax/igx-330, UNTESTED, not pushed; resume agent a7011fd7c77426d67 when RAM >= 3 GB (11 pytest sessions at 20:20, 2 GB free). Freeze proposal sent to Operator.
- HITL classification (static): LKW runtime gets no `checkpoint_store` (`host_runtime_composition.py:198-219`) while resume routes read one; no G2 criterion names it, but LKW ARCHITECTURE.md:1265/1484 documents resume. Deliver after #1105 merges (same files): pass the store, verify `long_running_scheduler_enabled` and `disable_human_decision_persistence`, add a pause/resume test.

## PAUSE 2026-12-07 (Operator: "pauza")

Resume only on the Operator's word. State:
- #1105: agent aa9d6cd86162cd0e1 stopped (was waiting on a Bash permission prompt); must merge development, drop duplicate release code (use #1134 mechanism), add close-path test; then independent review, Operator merge. Check its worktree before resuming (SendMessage resumes it).
- #1153 (T-356-A, head e1ea788a6), #1155 (redaction follow-up, head b855cf841): review requested; reviewer local_2ef8efa0 told to pause.
- #1148 (W3 records) open. Merged since last checkpoint: #1134, #1142, #1144, #1150, #1151, #1154.
- Then: LKW retention (EX-D8-01), HITL checkpoint store, Research vector store package (see G2 account C-04).
- Operator: baseline line 818, rulesets PT-S01..S03, merge #866 with a merge commit, #1145/#1136 decision.
- 27 merged worktrees removed.

## Wind-down 2026-12-08 (Operator: stop the roadmap, deliver uncommitted work, remove worktrees)

- #1105: 5 later commits (merge of development, duplicate release code removed, tests) exist only on local branch `igx/t-igx-224-a-followup` (head f187778c8). Push to `igx/t-igx-224-a-lkw-strict` is refused by the pre-push Ref gate on development commit 1c84252fb (#1124, no valid Ref). Not bypassed. Not reviewed.
- #1155: review and merge requested. Everything else of this session's worktrees was already pushed.
- Not delivered (other sessions' files): `EC_M003_CAMPAIGN_RUN.md` edits, `PERF_OPTIMIZATION_PLAN.md`.
