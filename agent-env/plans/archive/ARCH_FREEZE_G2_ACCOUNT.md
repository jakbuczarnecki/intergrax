# ARCH-FREEZE G2 account (2026-12-07)

Mandate: M-002 (account only; no product edit). G2 is **not set** (`ARCH_FREEZE_SHA_LADDER.md:26`); held-path guard is INACTIVE (`held_path_freeze.v1.json:3-4`).
Sources read from worktree `agent-aac0247258bd6e92a`; CP = main-checkout `agent-env/plans/ARCH_FREEZE_CLOSE_PLAN.md` (live file). No test, CI or GitHub query was run for this account.
Keys: RM = `qualification/ARCH_FREEZE_ROADMAP.md`; RW, LG, MEP = `arch_freeze_program/{RW_PLAN,ARCH_FREEZE_NODE_LEDGER,MEP-AF2_v2.1}.md`; V13 = `arch_freeze_program/rw_plan_binding_record/RW_PLAN_v13.md`; KR = `arch_freeze_program/KNOWN_RED_REGISTER.md`; `T:x` = `governance/tickets/T-IGX-x.md`.
In-flight ids per CP:74,78,87: strict LKW boot 224-A (was 217-A); GCA trust 223-A (was 220-A); D1+D2 221-A; D10 222-A; governance gates 207-A republish (CP:71).

## 1. Criteria (46 rows)

MET 17 | OPEN 11 | IN FLIGHT 3 | UNVERIFIED (needs a run or check) 5 | OPERATOR 2 | AUDIT 8. G-04 and G-06 are aggregates of the W and C rows. Updated at development `25e64b221` for #1077, #1079, #1085, #1086 (review PASS); unverified rows not yet re-measured.

| Id | Criterion | Source | Status | Evidence | Owner | Remaining |
|---|---|---|---|---|---|---|
| G-01 | SCOPE predecessors (M1, DS-1..4, DS-EXC, PT-V04, PT-B01/B02, REV-MASTER, RW-PLAN and audit) | RM:115, RW:1948 | MET | LG:64-67,71,77,84-85,142,151,174-175 | AF session | none |
| G-02 | OP-B 12 rows with red-first evidence | RM:31-32,58-60 | MET | CP:9-10,31 | AF session | none |
| G-03 | `verify_rw_plan_phase_check3.py --pre-g2` 12/12 at the G2 candidate | RM:60,115 | UNVERIFIED | `--pre-g2` exit 0 at f0395e69b (mechanical only, audit not performed); must re-run at the candidate | AF session | run on dev now, re-run at candidate |
| G-04 | Every open W3 ticket merged | RM:115, RW:1913 | OPEN | Rows W-01..W-21 | AF session | follows W rows |
| G-05 | Every RW section 17 item merged | RM:115, RW:1926-1930 | MET | verified at 5617c23b5: section 17 pre-G2 items present, tests pass (one failure is D-04) | AF session | none (re-run at candidate) |
| G-06 | CI green except the exact expected-red set | RM:111,115 | OPEN | CP:55,76,83; rows C-01..C-05. Sync PR 866 `ticket-governance` red: 21 squash commits with 2+ `Ref:` lines; fix = Operator merges 866 with a merge commit (no validator change) | AF session | C rows, ticket-governance on sync PR 866 |
| G-07 | CI-HEAD-RUN and EXPECTED-RED-PROBE re-run at the candidate | RM:93, LG:259,261 | UNVERIFIED | No candidate yet | AF session | CI head run and expected-red probe |
| G-08 | S1.6 dispositions recorded | RM:115, LG:214-218 | MET | 68/68 (CP:92-93); row claims not re-verified | AF session | re-verify row claims at candidate |
| G-09 | Absorbed scope test/script work (PT-E02, E03, R02, BND-CLOSURE) | RM:87,115 | OPEN | LG:237-238,245,258 (ledger dated 12-04) | AF session | PT-E02, E03, R02, BND-CLOSURE |
| G-10 | Rulesets PT-S01..S03 applied before G2 | RM:181 | OPERATOR | Live 2026-12-07: no S01 trial ruleset; development requires ticket-governance, ci-smoke, boundary-gates; missing ent-audit-fast, ent-audit-pr-gate, evol-x-b4-preflight | Operator | apply rulesets PT-S01..S03 |
| G-11 | Held-path guard active | RM:111 | OPEN | status INACTIVE, g2_sha null | AF session | activate guard with g2_sha at G2 |
| C-01 | Strict LKW host boots; LKW reds cleared | G-06 | IN FLIGHT | 224-A (CP:87); #1059 333 -> 197 red (CP:86) | AF session | review+merge #1134 first (PERF-OPT B2 coordination); then #1105 merges development, drops its duplicate thread cleanup (uses `register_startup_failure_release`), adds close-path regression test and pytest exit proof; independent review; Operator merge (conftest); then LKW reds |
| C-02 | Governance-tier gates on development | G-06 | MET | #1077 merged, review PASS (record #1103) | AF session | none |
| C-03 | EC campaign red and strict-path fault | G-06, RM:27-28 | MET | #1076, #1097, #1106 (strict-path fix, EC review PASS) merged | EC campaign | none |
| C-04 | Remaining reds classified or fixed | G-06 | OPEN | no_getattr, gate-test purity, doctor, contractor smoke (CP:55); ~94 Tier-3 (CP:50); prod_q 96 (CP:69). T-350-A (#1142 merged c3d69589c): R4 1 + census 2 fixed; EBH-5 now 2 (4 SQLite modules missing from touchpoint annex); launcher 6 (Research host: no tenant, then beta `inmemory` vector store refused in strict); ebh_7 certification pins differ from tree (re-certify at candidate); slow ebh_7 tests unmeasured | AF session | review #1142; EBH-5 classification; Research package after #1134: host takes a configured STABLE vector store + tenant from settings (LKW pattern), launcher tests select embedded `chroma`; profile default and strict refusal unchanged; also reconcile INMEMORY status (`shipped_manifests.py:61-64` STABLE vs provider manifest BETA, never by promoting it); ebh_7 re-certification; `test_pb_s13` exit code fixed (#1151, 453e317af; redaction gap -> T-357-A); other clusters |
| C-05 | KR-15 resolved or reclassified | RM:86, KR:34 | OPEN | 24 compat_x reds; one re-pin after last product change (CP:40,59) | AF session | one re-pin after the last product merge; check #1091 |
| C-06 | KR-16..19, KR-24 resolved | RM:86, KR:35-38,43 | MET | KR rows resolved; KR-24 has no recorded independent review | AF reviewer | record review of KR-24 |
| W-01 | 043-A/B/G/H, 051-D/E landed | RM:64, RW:1953 | MET | Tickets implemented_pending_pt_q02 (PT-Q02 is after G2) | AF session | none before G2 |
| W-02 | 043-C closure | RM:75 | AUDIT | quality_gate; no Review PASS line seen | AF reviewer | audit verdict |
| W-03 | 043-D/E/I, 044-F, 046-D, 051-I closure | RM:76 | AUDIT | quality_gate; PASS seen only on 043-I | AF reviewer | audit verdicts |
| W-04 | 8 embedding-config failures classified | RM:76 | MET | #1120 merged (2081c5444), review PASS | AF session | none |
| W-05 | 043-N, 043-M | RM:77 | AUDIT | quality_gate; 043-M PASS, 043-N none seen | AF reviewer | 043-N verdict |
| W-06 | 043-F: 12 negative tests, config_x green | RM:78 | AUDIT | verified at 5617c23b5: config_x 189 passed; T-043-F still draft, no audit recorded | AF reviewer | audit of 043-F |
| W-07 | 043-J (FRZ-BND-06) part 2: E2 and ratification | RM:66 | AUDIT | T:043-J:156-158; CP:58 | AF reviewer | E2 and ratification |
| W-08 | 051-C: EX-D2-01/02/05/07, EX-L-05, PDC-D2-R004 | RM:79 | UNVERIFIED | in_progress, "trust slice green; not closed" | AF session | extras profile run for EX-L-05, PDC-D2-R004 |
| W-09 | 051-N incl. EX-D1-02: revoked package refused through each launcher | RM:80, V13:436 | IN FLIGHT | #1113 review PASS recorded (#1122); EX-D1-02 not marked closed: reference launcher accepts NOT_COMPOSED trust admission | AF session | close reference-launcher NOT_COMPOSED gap |
| W-10 | EX-D8-01: shipped composition enforces retention/TTL, AUDIT_EVIDENCE producer | V13:452, MEP:300 | OPEN | Section 3; CP:82 | AF session | compose retention on LKW after #1105 |
| W-11 | EX-D5-03: promotion authorization (D10=A) | RM:81, V13:477 | MET | #1079 merged, review PASS; caller digest is a declared limit; register row follow-up | AF session | register row |
| W-12 | EX-L-01, EX-L-11 incident scenario green | RM:81 | IN FLIGHT | Owned by M-008 / T-IGX-297-A (another session, #1121 merged by Operator); 75 failed / 210 passed before (T:051-F:35) | M-008 / T-297-A | scenario green; Operator merge |
| W-13 | EX-L-13 | RM:81 | MET | verified at 5617c23b5: trace bridge tests pass; 202-A review PASS | AF session | none |
| W-14 | PDC-D5-R002 | RM:81 | AUDIT | Fixed under 211-A; independent acceptance pending (T:051-F:39) | AF reviewer | acceptance of PDC-D5-R002 |
| W-15 | EX-D3-04, D1-R015, D6-R015, DEBT-04, REG-09 | RM:68,81 | MET | T:051-F:37-38,40-41 (REG-09 at test level) | AF session | none |
| W-16 | 051-G TYP-05 ratchet (D2=A) | RM:67,82 | OPERATOR | Measured Any 138, object 352, dispatch 24; `typ_ratchet_baseline.v1.json:818` still 358 (outside M-002) | Operator | edit ceiling line 818 |
| W-17 | 078-C (+RPL-04) | RM:83 | OPEN | plan_approved; refresh after W-16 | AF session | 078-C after W-16 |
| W-18 | 051-H (FRZ-DEBT-03) | RM:65 | AUDIT | CP:58: no product package, needs audit/Operator | AF reviewer | audit of 051-H |
| W-19 | 051-A tenant defaults | RM:84 | UNVERIFIED | "Product wave not closed". Static check 2026-12-07 corrects CP:28: a keyed caller is tenant-bound on run-async, cancel, autonomy and resume (`harness_principal.py:134-138`); only the no-auth branch (no key, no identity provider; `harness_task_routes.py:173-179`) trusts the body tenant. Open: is that branch reachable under STRICT, and the checkpoint introspection route (T-IGX-186-A:27). T-301-A (#1127, review pending): both were fail-open and are fixed. Residual after merge: hosts skipping `wire_application_identity` ignore their identity provider and bind an env key to tenant `default`; `GET /v1/tasks/{task_id}/status` not tenant-bound; tenant sources on interaction intake and application run routes. #1127 PASS recorded (#1150). T-355-A (was 340-A, #1144; renumber + conflicts in progress, code review of 3cd2ba7b3 no blocker) closes these three; still open: local_workspace run routes (after #1105), lab intake, scaffold `body.tenant_id`, attestation `GET /poc/runs/{run_id}/boundary-events`, `run-async` TypeError with SQLite index; 49 failed + 17 errors in the touched apps' tests, same list as base | AF session | T-355-A merged (#1144); listed residuals. W3 closure records: #1148 open; FAIL 043-D, 051-I, 043-N (red tests) to fix |
| W-20 | 078-D (FRZ-TEN-02/07) | RM:69 | AUDIT | verified at 5617c23b5: NT-TEN probes and propagation checker pass; no Review line on T-078-D | AF reviewer | Review line on T-078-D |
| W-21 | 078-E, 046-G, 065-A | RM:85 | UNVERIFIED | 046-G PASS; others not recorded landed | AF session | 065-A verifier run and review; 078-E |
| D-01 | 052-I, K3 guard, 053-H/I Part A, 052-B, 052-E, PT-C01 merged | RM:101-106,108 | MET | CP:95 | AF session | none |
| D-02 | 052-I completeness (workflow of 115-B) and 053-I A1 review | RM:101-104 | MET | verified at 5617c23b5: held-path workflow contract test passes; 053-I PASS includes A1 | AF session | none |
| D-03 | OD-AF-17 allowlist (D1=A) | RM:107 | MET | #1086 merged, review PASS; 12 `ebh_7` reds pre-exist on development (C-04) | AF session | none |
| D-04 | 046-H (PT-G01) green at candidate | RM:109 | MET | #1120 merged, review PASS; re-run at candidate | AF session | re-run at candidate |
| N-01 | Diagnostic runs PT-V02..V06; PT-V04's 3 reds dispositioned | RM:93, LG:252-256 | OPEN | PT-V06 run: 107 failed undispositioned; V05 has no command; V02..V04 not run | AF session | disposition PT-V06 failures; run V02-V05 |
| N-02 | PT-AUD-ENF1/12, PT-E05, PT-R03 | RM:93, LG:222-223,240,246 | OPEN | Ledger residual; no later closure seen | AF session | PT-AUD-ENF1/12, PT-E05, PT-R03 |
| N-03 | CLOSED-WORLD strict certify at candidate | LG:260 | MET | #1120 merged, review PASS; strict-certify re-run at candidate | AF session | re-run at candidate |
| N-04 | VALIDATOR-HARDEN | LG:293 | OPEN | No ticket | AF session | open ticket and implement |

## 2. Blockers by functional result

1. **Strict shipped hosts compose their protections** (W-09, W-10, C-01): 224-A, then retention on LKW; 223-A in parallel.
2. **Tree is green and every red is accounted** (G-06, C-02..C-05): EC fix, 207-A, red clusters, full CI dispatch, then the single KR-15 re-pin.
3. **Decided gate semantics enforced** (D-03, W-11, W-16, then W-17): 221-A and 222-A. 222-A must bind agent, version, revision digest and stage transition, read from `git show origin/development:<path>`.
4. **Incident scenario runs on the current ports** (W-12): waits only for the mandate extension.
5. **Every W3 claim independently accepted** (W-02..W-08, W-13, W-14, W-18..W-21, G-09, N-01..N-04): review and run work, no known redesign.

Critical path: 224-A -> retention composition -> EC/other product merges -> full CI dispatch and triage -> KR-15 re-pin -> G-03, G-07, N-03, D-04 at one candidate -> record G2, activate guard.
Parallel now: results 3, 4 (after extension), 5, 223-A, 207-A, rulesets. All product work must merge before the KR-15 re-pin. Independent review precedes merge (CP:75).

## 3. Retention (EX-D8-01)

Delivered by #1067 (T:218-A, review PASS): the Legal host passes durable queue inputs, SQLite artifact store, audit recorder on the platform document store and tenant ids to `wire_optional_queue_execution`; fails closed on missing/inconsistent settings and `SHARED_MULTI_HOST`; beat schedule carries the sweep; tests use a Celery double and a relaxed host posture.

Open:
- STRICT Legal host does not start from repository configuration (beta in-memory vector store, no OTLP endpoint, notification channel, host tenant or qualified memory provider; T:218-A:36).
- No writer: `RuntimeContext.artifact_store` (`agent_runtime_context.py:128`) is not passed by the host context builder (`runtime_config_bridge.py:320-325`). The existing large-tool-output writer (`plan_context_invocation.py:59-77`) therefore stays inactive; no caller of `create_artifact` found. The sweep would sweep an empty store.
- Worker needs an activated `ProductionProcessComposition` (`legal_application/host/main.py:52-62`); `run()` exits 1 and no shipped worker command builds it. Beat tick unverified (CP:65).

Recommended smallest path (no new vendor, Docker or production configuration), after 224-A:
1. Do not repair Legal's configuration gaps. Compose retention on the LKW host (CP:82). LKW has its own background worker (`local_workspace_application/host/background_worker_factory.py`) with no sweep: register the existing worker artifact services and `schedule_artifact_retention_sweep` there; move the Legal `retention_wiring.py` logic to `intergrax/applications/_shared/` rather than copy it.
2. Pass the same store through `runtime_config_bridge.py` into `RuntimeContext`, so writer and sweeper share it.
3. Ship a worker factory that obtains the process composition from the same lifecycle launcher as the API process.
4. Tests: strict boot with env set by the test; large tool output creates an artifact; registered sweep handler past TTL deletes it and writes AUDIT_EVIDENCE; missing settings refuse; another tenant's artifact survives.
- Broker: strict posture refuses only `memory://` (`production_queue_resolver.py:58`). A live worker+beat run over an existing kombu transport is unverified (filesystem transport on Windows may need pywin32). Whether acceptance needs a live run is for the independent audit.
- The MEP:300 alternative (responsibility statement plus fail-closed gate) is an Operator choice; not recommended.

## 4. platform_proofs: M-002 extension

Add to `allowed_paths` of `governance/mandates/M-002.yaml` (Operator only): `platform_proofs/scenarios/ai_incident_investigation/`

| Path under that directory | Why |
|---|---|
| `application/scenario.py` | Proven: line 415 calls `platform.nexus_loop`, which `ScenarioRuntimeComposition` no longer has (57 of 75 reds stop there). Lines 88, 431-432 raise `incident_terminal_state_not_accepted` behind it |
| `application/{runtime_composition,validation,critic_adapter,investigator_agent}.py`, `fixtures/lab_planner_llm.py` | Candidates for the second layer and the other 18 reds; root cause not established, so a one-file grant risks a second extension |

Already allowed: the finalize method on the trace-lifecycle port (`intergrax/contracts/host_orchestration_application_wiring_target.py:62`, `application_host_orchestration_session.py`, `environment_orchestration_materialization.py:48`) and tests under `tests/unit/platform_proofs/`. All of `platform_proofs/` is not needed. Rejected: re-adding `nexus_loop` to the composition (undoes the port boundary).

## 5. Operator decisions and actions

1. Extend M-002 (Section 4).
2. Apply rulesets PT-S01..S03 (human-only GitHub settings).
3. EC campaign: require its product changes on development before G2, or hold them until after (EC gives no pre-G2 promise, CP:79).
4. Protected paths: the part of no_getattr under `scripts/governance/igx_gov/` is outside M-002; change it or record an exact expected-red entry. Any other expected-red entry is likewise Operator-only.
5. Record D1 (OD-AF-17), D2, D10 in the Operator decision register if acceptance reads it (path outside M-002).
6. Ratifications, to confirm still open before asking: 043-J part 2, 051-H, 051-N Q-AB-02/04/06/07, PT-R03 owners (CP:23,58).

## Risks and escalation triggers

- `scope`: a platform_proofs second layer outside the granted directory; LKW worker cannot carry a periodic sweep without new infrastructure.
- `architecture`: decision-packet D13 (NT-PRD-08-2, `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:922`) is not a literal G2 clause, but ruling it after G2 could reopen product work; get the independent ruling first.
- `contradiction`: ledger (12-04), ticket lifecycle lines and CP disagree in places; UNVERIFIED rows must be settled by evidence, not by lifecycle text.
- Held-path: any product merge after G2 invalidates the candidate.
