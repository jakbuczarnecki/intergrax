# AFS-W6-08 independent verdict: HIST-85 sample re-judging and ENT-AUDIT-X N3 disposition

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (Stage W6, AFS-W6-08)

| Field | Value |
| --- | --- |
| Item | AFS-W6-08 |
| Auditor session | `local_11da1461-1388-444e-977b-5f04f703d652` |
| Audit pin (origin/development) | `3c29c4e107f8f09fa5479ccd7d5d684996b163cb` (contains the W6-08 package, #2158) |
| HIST-85 worker baseline | `ba07ebaa34d04633bd60510f68c18346b1ef160d` |
| ENT-AUDIT accepted baseline (W5-11) | `38db01540ecb797108ae6d9a054f23205f96f675` |
| **HIST-85 sample verdict** | **FAIL** (25 of 34 rows agreed; bar 31 of 34) |
| ENT-AUDIT CHANGED-SINCE rerun (with extras) | GREEN: PASS, 31 of 31 executed, 0 skipped, 0 findings, exit 0 |
| **ENT-AUDIT-X (N3)** | **NOT CLOSED** |

## 1. Independence

- This session is not one of the HIST-01, HIST-02 or HIST-03 workers, did not write the W6-08 package (#2158) and did not run the executor's ENT-AUDIT run recorded in `RUN_RECORD.md`.
- Exposure note: while locating evidence, this session read the first rows of the earlier campaign-A sample review `enterprise_quality_oversight/campaign_a/A3/hist85_sample.md` (30 of 33 agreed; disputed BND-05, PRD-07, BND-01). Every judgment below rests on its own `git show ba07ebaa3:<path>` or matrix evidence, not on that file; it disagrees with it on several rows (PRD-07 and BND-01 agreed here; CTR-01, CTR-02, CTR-06, PLG-01, REL-07, REL-09, REL-10, TYP-01 disputed here).

## 2. Inputs (sha256)

| File | sha256 |
| --- | --- |
| `w6_08/HIST85_SAMPLE.jsonl` | `a641386791a61bc92d1507b7d34d35a179759b9216fa752db7d8037b382bf9f6` |
| `w6_08/PREREGISTRATION.md` | `b16717c07f1c1ca726679c18770169e3c220e14d51547a71653620b65582eee4` |
| `w6_08/AUDITOR_HANDOFF.md` | `dd4089aceb9e62f2380dc684ec876f8fe7707795b51a356db35c3c75d290d5fd` |
| `w6_08/RUN_RECORD.md` | `75f928b5c9f94d2540e1ce129ad43089c398af53373c3097bb7b74054d467521` |
| `w6_08/draw_hist85_sample.py` | `217c49223d671213ce3e3cad0da12057f212ae0f2aeab9ebdb4778fa80985d40` |
| `historical_certification_campaign/HISTORICAL_FRZ_85_FINAL_DISPOSITION_MATRIX.json` | `7c1b1181ef9c1da468f61ee28e78c03cabd78bec3da3bdb93c5c096268966a4e` |
| Auditor preregistration (session file, before any judgment or run) | `d2e5d90620da82d31204b9b66510ce49269f378770fddfe5359c8af566c6ccbe` |

## 3. Preregistration (written before judging and running)

- (D) Redrawing the sample with `draw_hist85_sample.py` and the published seed reproduces `HIST85_SAMPLE.jsonl` byte for byte.
- (R) The ENT-AUDIT CHANGED-SINCE run since `38db015`, with the optional extras installed, executes 31 of 31 planned checks with 0 failures and is not BLOCKED.
- (J) Executor bar: PASS_SCOPED iff the auditor agrees on at least 31 of 34 rows and each disagreement has a defect row; otherwise FAIL.
- (J-crit) A `VALID_SCOPED_PASS_CANDIDATE` row is agreed iff no defect against the requirement existed at `ba07ebaa3` (either verified at the base, or a later CODE_FIX whose defect is present in git at `ba07ebaa3`) and the cited evidence exists. A gap-class row is agreed iff the gap is real and the class does not understate it; a subtype naming difference counts as agreement while the state still blocks promotion, unless the worker called the code compliant. Each disagreement gets a defect row with a `git show ba07ebaa3:<path>` reference.
- (N3) ENT-AUDIT-X is CLOSED iff R is GREEN and J is PASS_SCOPED; CONDITIONAL iff J is PASS_SCOPED but R cannot run; otherwise NOT CLOSED.

## 4. Results

### 4.1 (D) Sample reproduction

Redraw with `w6_08/draw_hist85_sample.py` and the published seed (output under `.tmp/session/audit-w6-08/sample_redraw.jsonl`): IDENTICAL to `HIST85_SAMPLE.jsonl` (byte compare). Strata: A = 19 VALID_SCOPED_PASS_CANDIDATE, B = FRZ-BND-01, C = 14 seeded gap rows. PASS.

### 4.2 (J) Row judgments

Levels: E3 = defect seen in code at `ba07ebaa3`; E2 = defect recorded by a WP-4 CODE_FIX row and consistent with code; E1 = matrix or ruling evidence only; E0 = agreement on the record.

| # | Row | Worker class | Auditor | Level | Reason |
| --- | --- | --- | --- | --- | --- |
| 1 | FRZ-BND-05 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E3 | Tier-2 agents construct the Tier-1 `RuntimeContext` directly, outside sanctioned composition (A4-015, WP-4 CODE_FIX T-IGX-043-H). D-01. |
| 2 | FRZ-CTR-01 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E3 | `NativeOllamaAdapter` declares `supports_streaming()` and `supports_tools()` True but has no `stream_with_tools`, so the base raises `NotImplementedError` (PDC-D3-R006, PDC-D3-R022; WP-4 CODE_FIX T-IGX-051-D). D-02. |
| 3 | FRZ-CTR-02 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E3 | Concrete vendor SDK import outside the adapter layer: `intergrax/multimedia/images_loader.py:6 import ollama` (WP-4 CODE_FIX, "verified at the base"). D-03. |
| 4 | FRZ-CTR-06 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E3 | Same `import ollama` in a non-adapter module encodes a concrete vendor (WP-4 CODE_FIX; the HostDeploymentProfile part was RESOLVED_AT_BASE). D-03. |
| 5 | FRZ-OBS-01 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | WP-4 requalification only; no defect row; worker's residual risk is honest about scope. |
| 6 | FRZ-OBS-02 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | As OBS-01. |
| 7 | FRZ-OBS-03 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | As OBS-01. |
| 8 | FRZ-PLG-01 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E2 | Evaluators are not behind one platform contract: at least ten separate `*Evaluator(Protocol)` classes at the base (`goal_evaluation_ports.py:79`, `capability_catalog/governance.py:50`, `contracts/decision_authorization.py:469`, ...); PDC-D5-R005 PARTIAL; WP-4 CODE_FIX T-IGX-043-J. D-04. |
| 9 | FRZ-PLG-04 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | WP-4 DECISION, no code defect named. |
| 10 | FRZ-PRD-07 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | WP-4 VERIFY_TEST; residual risk (P2-C partial log) disclosed; no defect found. |
| 11 | FRZ-REG-10 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E1 | WP-4 DOC_PATCH (32 vs 35 modules) was disclosed by the worker (H01-F008); doc-only. |
| 12 | FRZ-REL-04 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | Requalification only. |
| 13 | FRZ-REL-06 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | Requalification only. |
| 14 | FRZ-REL-07 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E3 | Hidden fallbacks at the base: Kafka/RabbitMQ silently become eager Celery on `memory://` (`applications/_shared/queue_worker_wiring.py`, comment at line 70, A4-036); in-memory Kubernetes scaler when `INTERGRAX_KUBERNETES_URL` is unset (`intergrax/runtime/capacity/production_adapters.py:88`, A4-035). WP-4 CODE_FIX T-IGX-043-B. D-05, D-06. |
| 15 | FRZ-REL-08 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | Requalification only. |
| 16 | FRZ-REL-09 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E3 | Queue overload semantics are not explicit when the configured broker is replaced by an in-process eager queue (A4-036). D-05. |
| 17 | FRZ-REL-10 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E3 | Saturation handling degrades to an in-memory scaler with fixed replicas, and the readiness check then reads that fake observation (`production_adapters.py:88`, `:153`; A4-035). D-06. |
| 18 | FRZ-REL-11 | VALID_SCOPED_PASS_CANDIDATE | AGREE | E0 | Requalification only. |
| 19 | FRZ-TYP-01 | VALID_SCOPED_PASS_CANDIDATE | DISAGREE | E1 | Worker relied on the Q2-D2 Path B ruling; the Q2-D2 widening in the Nexus local wrapper was present at the base and the acceptance matrix (Appendix C2, DP-36) moves the row to CODE_FIX (T-IGX-051-G). D-07. |
| 20 | FRZ-BND-01 | QUALIFICATION_GAP | AGREE | E1 | Worker downgraded itself on replay (EBH-4 gate red at the pin); gap real. |
| 21 | FRZ-BND-04 | IMPLEMENTATION_GAP | AGREE | E1 | Nexus encapsulation gate fails at the pin (`tool_operation_recovery.py:22`); WP-4 CODE_FIX agrees. |
| 22 | FRZ-CTR-03 | EVIDENCE_GAP | AGREE | E0 | Three scoped surfaces only; WP-4 requalification. |
| 23 | FRZ-OBS-06 | SSOT_DRIFT | AGREE | E0 | WP-4 DOC_PATCH; same drift. |
| 24 | FRZ-OBS-07 | SSOT_DRIFT | AGREE | E0 | As OBS-06. |
| 25 | FRZ-OWN-05 | QUALIFICATION_GAP | AGREE | E1 | WP-4 CODE_FIX (duplicates); worker did not claim compliance ("not whole-platform ownership closure"); subtype difference, still blocks promotion. |
| 26 | FRZ-PLG-03 | EVIDENCE_GAP | AGREE | E0 | RAG graph scope only; WP-4 DECISION. |
| 27 | FRZ-PRD-04 | QUALIFICATION_GAP | AGREE | E0 | Mechanical BLOCKER pinned; WP-4 DECISION. |
| 28 | FRZ-PRD-08 | QUALIFICATION_GAP | AGREE | E1 | Worker states HTTP re-entry NOT PROVEN and IN_SCOPE_BLOCKER; WP-4 CODE_FIX; subtype difference. |
| 29 | FRZ-REG-09 | QUALIFICATION_GAP | AGREE | E1 | Worker names missing gates; WP-4 CODE_FIX (SDK imports in banned lists); no compliance claim. |
| 30 | FRZ-REL-01 | EVIDENCE_GAP | AGREE | E0 | WP-4 DOC_PATCH; checklist cell empty. |
| 31 | FRZ-REL-02 | QUALIFICATION_GAP | AGREE | E0 | WP-4 DOC_PATCH. |
| 32 | FRZ-REL-03 | QUALIFICATION_GAP | AGREE | E0 | WP-4 DECISION. |
| 33 | FRZ-REL-05 | QUALIFICATION_GAP | AGREE | E0 | WP-4 DECISION. |
| 34 | FRZ-RPL-04 | INDEPENDENT_AUDIT_GAP | AGREE | E1 | WP-4 CODE_FIX (DP-36); worker records "51 NYQ"; no compliance claim. |

Tally: 25 agree, 9 disagree. Stratum A (19 pass candidates): 10 agree, 9 disagree. Strata B and C (15 gap rows): 15 agree.

### 4.3 Defect rows

| Id | Rows | Evidence at `ba07ebaa3` |
| --- | --- | --- |
| D-01 | BND-05 | `git show ba07ebaa3:agents/boundary_demo/boundary_demo_agent.py` (line 87 `RuntimeContext.build(`), `agents/external_contractor_adapter/external_contractor_adapter_agent.py:117`, `agents/organization_worker/organization_worker_agent.py:117` |
| D-02 | CTR-01 | `git show ba07ebaa3:intergrax/llm_adapters/providers/native_ollama_adapter.py` (lines 506-516 flags True; no `stream_with_tools`), base `intergrax/llm_adapters/base/base_llm_adapter.py` (`stream_with_tools` raises `NotImplementedError`) |
| D-03 | CTR-02, CTR-06 | `git show ba07ebaa3:intergrax/multimedia/images_loader.py` line 6 `import ollama` (only non-adapter `ollama` import) |
| D-04 | PLG-01 | `git grep -n -E "^class \w*Evaluator\w*\((Protocol|ABC)" ba07ebaa3 -- intergrax` (at least ten unrelated evaluator protocols) |
| D-05 | REL-07, REL-09 | `git show ba07ebaa3:applications/_shared/queue_worker_wiring.py` lines 69-71 and `broker_url="memory://"` |
| D-06 | REL-07, REL-10 | `git show ba07ebaa3:intergrax/runtime/capacity/production_adapters.py` lines 88 and 153 |
| D-07 | TYP-01 | `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` row FRZ-TYP-01 and Appendix C2 (DP-36: remediate, T-IGX-051-G) |

All seven defects are already tracked by WP-4 CODE_FIX rows or by Appendix C2; none is new. The disagreement is with the HIST-85 classification, not with the current remediation plan.

### 4.4 HIST-85 sample verdict

25 of 34 < 31 of 34: **FAIL**. The result is robust: counting only the E3 rows whose defect sits in product code at the base (CTR-01, CTR-02, CTR-06, REL-07, REL-09, REL-10, BND-05) already gives 27 of 34. The failure is concentrated in stratum A: the VALID_SCOPED_PASS_CANDIDATE class is not reliable for the HIST-02 contract rows and the HIST-03 reliability rows, so the 19 pass candidates of the matrix cannot be promoted on the HIST-85 record alone. The gap classes (strata B and C) are reliable.

### 4.5 (R) ENT-AUDIT CHANGED-SINCE rerun with extras

Environment: `uv sync --frozen --extra dev-ci --extra dev-ci-rag` (rc 0); `duckdb` and `qdrant_client` import.

```text
uv run python scripts/enterprise_audit/run_enterprise_audit.py --mode CHANGED-SINCE --since-sha 38db01540ecb797108ae6d9a054f23205f96f675 --output-dir .tmp/proof/audit-w6-08/run1
```

Result at `3c29c4e107`: status `PASS`, exit code 0, `certifying_run` true, `checks_planned` 31, `checks_executed` 31, `checks_skipped` 0, `findings_total` 0, `vbn_domains_accounted` 31, `coverage_label` PARTIAL, check manifest digest `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`, wall time 20 min 57 s. Report `enterprise_audit_report.json` sha256 `e270c08ffb13dba14525c65cc12c4fd455084bd14833f7fe956060d6ff391c19` (not committed; under `.tmp/proof/audit-w6-08/run1/`).

(R) matches the preregistered expectation. The executor's BLOCKED run in `RUN_RECORD.md` (ENT-A-PRD-01 and VBN-REACHABILITY) was an environment gap (missing `qdrant-client` and `duckdb` extras), not a product failure: with the extras installed both checks pass.

## 5. ENT-AUDIT-X disposition (N3)

**NOT CLOSED.** Per the preregistered rule, CLOSED needs J = PASS_SCOPED; J is FAIL. The ENT-AUDIT rerun (4.5) is GREEN, so the mechanical half of ENT-AUDIT-X holds; the blocker is only the HIST-85 sample. Carried open items: F-W511-005 (FRZ-AUD-10 COMPENSATING), DF-033.

The handoff suggests an IIAC session directory `iiac_evidence/ENT-AUDIT-X/audit/w6_08_<sha>/`; per the W6 auditor brief this record is published instead at `w6_audits/AFS_W6_08_INDEPENDENT_VERDICT.md`. No IIAC manifest is written because no closure is claimed.

## 6. NOT RUN

None. No Docker, Operator-mode or heavy runs were needed.

## 7. DF candidates (acceptance first; not fixed here)

- DFC-W6-08-1: the HIST-85 VALID_SCOPED_PASS_CANDIDATE class disagrees with code at its own baseline on 9 of 19 sampled rows (47 percent). The 19 matrix pass candidates should be re-judged in full, or treated as gap rows, before any promotion that cites HIST-85.
- DFC-W6-08-2: FRZ-CTR-01 capability flag mismatch (D-02): `NativeOllamaAdapter` advertises streaming and tools while `stream_with_tools` is not implemented. Check that the T-IGX-051-D scope names the native adapter, not only `OllamaAdapter`.
- DFC-W6-08-3: `RUN_RECORD.md` lists the W6-08 executor run as BLOCKED only because the optional extras were absent; the package's run instructions should name `--extra dev-ci --extra dev-ci-rag`.

## Addendum A1 (2026-12-18): application of the Operator ruling R-W6-08

Auditor session: `local_11da1461-1388-444e-977b-5f04f703d652` (same auditor as the verdict above). Addendum pin: origin/development `60e71d74a0f9280f368140e8b2416454047ba49f`.

Ruling source: `OPERATOR_DELEGATED_RULINGS_2026-12-17_W6.md` (merged in #2167, `43ae4352431c3e70bc481f72202edc28151197d4`; file sha256 `22e14cd0e2eda08bca60c96db434904e9b8269db7368848f713a09ab904d26fd`), ratified by the Operator in chat on 2026-12-18 ("Ratyfikuję #2167"; English gloss: "I ratify #2167"), as relayed by the orchestrator session.

Tree identity: `git diff --stat 3c29c4e107f8..60e71d74a0f9 -- intergrax agents applications scripts/enterprise_audit` is empty, so the ENT-AUDIT rerun (section 4.5) still describes the code at the addendum pin.

### A1.1 Ruling as applied

- R-W6-08 **explicitly waives** the preregistered 31/34 bar. It does not rule the bar met. The HIST-85 sample result stays **FAIL (25/34)**; sections 4.2-4.4 are unchanged.
- The ruling's basis matches section 4.3: all 9 disagreements (BND-05, CTR-01, CTR-02, CTR-06, PLG-01, REL-07, REL-09, REL-10, TYP-01) are defects present at `ba07ebaa3` and already tracked (D-01..D-07); none is new.
- Preregistered N3 rule with the waiver substituted for the J condition: R is GREEN (31/31, 0 findings), and J is waived instead of PASS_SCOPED.

**ENT-AUDIT-X verdict (A1): CLOSED by Operator waiver of the HIST-85 bar.** The bar is not met.

### A1.2 Auditor's own judgement and what remains

The waiver, as written, closes ENT-AUDIT-X only as a family disposition: the mechanical half (ENT-AUDIT rerun) is green, and the HIST-85 half is closed by waiver. It does not make HIST-85 a usable basis for anything else. The following remain and are not claimed:

- DFC-W6-08-1 stays open. HIST-85 alone cannot support any FRZ promotion. The 19 matrix VALID_SCOPED_PASS_CANDIDATE rows (and the pass candidates outside the sample) must be re-judged in full, or treated as gap rows, before any promotion cites HIST-85. The ruling says the same.
- Residual risk: 9 of 19 sampled pass candidates (47 percent) disagree with code at their own baseline, so unsampled pass candidates may hide further baseline defects. The 9 defects stay unrepaired until their CODE_FIX rows (T-IGX-043-B, -H, -J; T-IGX-051-D, -G; WP-4 CODE_FIX for `images_loader.py`) are executed.
- Carried open items from the handoff: F-W511-005 (FRZ-AUD-10 COMPENSATING) and DF-033.
- DFC-W6-08-2 and DFC-W6-08-3 are unchanged.

### A1.3 Status change made by this addendum

| Family | Before | After (A1) |
| --- | --- | --- |
| ENT-AUDIT-X (N3) | NOT CLOSED | CLOSED by waiver of the HIST-85 31/34 bar (sample result FAIL 25/34 stands) |
| HIST-85 sample | FAIL | FAIL (unchanged) |
