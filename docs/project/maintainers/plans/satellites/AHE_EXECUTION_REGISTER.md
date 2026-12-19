# Adaptive Harness Evolution — Execution Register

**Roadmap:** [ADAPTIVE_HARNESS_EVOLUTION.md](ADAPTIVE_HARNESS_EVOLUTION.md) · **Mapping:** [AHE_REQUIREMENTS_TRACEABILITY.md](AHE_REQUIREMENTS_TRACEABILITY.md) · **Archive:** [AHE_HISTORICAL_RECORDS.md](AHE_HISTORICAL_RECORDS.md)
**Observed at:** `development` `c85c884a19e12da7a795912c54fbe4d9ad5224a5`

Records state. It grants nothing, and no entry here is an acceptance. No tests were run for this observation: results are as **reported** by their sources, including CI results read from GitHub Actions. The [W1 and W2-B01 decision package](../../qualification/ahe_w1/W1_W2B01_DECISION_PACKAGE.md) records test results of the earlier SHA `5617c23b5`. No campaign was run. Later documents: [W1 and W2-B01 current state](../../qualification/ahe_w1/W1_W2B01_CURRENT_STATE.md) (P16, PR #1321) and [W7 decision package D1-D8](../../qualification/ahe_w7/W7_DECISION_PACKAGE_D1_D8.md) (PR #1319); both issue no verdict.

**Certification authority:** on 2026-12-07 the Operator stated in chat that the Operator is the certification authority for W1 and W2-B01. This designates the authority; it records no acceptance.

**Sequencing decision:** on 2026-12-07 the Operator answered "Tak, implementuj W2" to whether W2-03..05 may be implemented before formal W1 and W2-B01 acceptance. It changes sequencing only; acceptance is still required to close.

Implementation state: `INTEGRATED` (code on `development`), `PARTIAL`, `NOT_IMPLEMENTED`, `DOCUMENT`. `PENDING_QUALIFICATION` = implemented on `development`, not independently qualified. Acceptance state: `ACCEPTED` / `CLOSED` only where an authority recorded it; otherwise `NOT_RECORDED`.

## 1. Package status

| Package | Implementation | Formal acceptance | References | Gap / open qualification |
|---|---|---|---|---|
| AHE-W0-01 | DOCUMENT | CLOSED (AHE-W0-SETTLEMENT-01, revision 1.3) | AHE-W0-IQ-01; F-AHE-01 waiver | Revision 2.0 not audited |
| AHE-W0-02 | DOCUMENT | CLOSED | OD-AHE-02 | — |
| AHE-W0-03 | DOCUMENT | CLOSED | W1 contract (archive A4) | — |
| AHE-W1-01 | INTEGRATED, PENDING_QUALIFICATION | ACCEPTED (LAB) | W1-B01 commits; PR #815 | Mandatory before W1 closure; F-AHE-05, F-AHE-08 |
| AHE-W1-02 | INTEGRATED, PENDING_QUALIFICATION | ACCEPTED (LAB) | PR #815 and corrective PRs | §3 residuals |
| AHE-W1-03 | INTEGRATED, PENDING_QUALIFICATION (test-owned execution port) | ACCEPTED (LAB) | same | No qualified real root execution composition owned by Execution (R-11) |
| AHE-W1-04 | INTEGRATED, PENDING_QUALIFICATION | ACCEPTED (LAB) | same; PR #911; T-IGX-230-A | Token counts not re-derivable |
| AHE-W1-05 | INTEGRATED, PENDING_QUALIFICATION (witnesses executed) | ACCEPTED (LAB) | AHE-0005 report; [T-IGX-230-A evidence](../../qualification/ahe_w1/W1_GAP_CLOSURE_EVIDENCE.md) | Independent qualification and AUD dispositions open |
| AHE-W2-01 | INTEGRATED (contracts, static gate) | NOT_RECORDED | PR #896, T-IGX-132-A | W2-B01 acceptance |
| AHE-W2-02 | INTEGRATED (W2 controller), PENDING_QUALIFICATION | NOT_RECORDED | PRs #896, #1129, #1133; T-IGX-310-A, 311-A | Test-owned execution port (R-11) |
| AHE-W2-03 | INTEGRATED, PENDING_QUALIFICATION | NOT_RECORDED | PRs #1129, #1133; T-IGX-310-A, 311-A | Cancellation observed between dispatch batches |
| AHE-W2-04 | INTEGRATED, PENDING_QUALIFICATION | NOT_RECORDED | PRs #1129, #1133; T-IGX-310-A, 311-A | Composite has no sealed evidence bundle |
| AHE-W2-05 | INTEGRATED, PENDING_QUALIFICATION | NOT_RECORDED | PRs #1129, #1133; T-IGX-310-A, 311-A | W2 controller does not use W3 selection, W4 experience or W5 stopping and economics; independent certification open |
| AHE-W3-01 … W3-04 | INTEGRATED, PENDING_QUALIFICATION (optional in the W1 controller) | NOT_RECORDED | PRs #1063, #1119, #1125; T-IGX-231-A, 294-A, 305-A | Not wired into the W2 controller; the W1 controller ranks one candidate; blinding removes known identity tokens only; human intervention counts have no canonical producer; AHI-ADAS-30 status unchanged |
| AHE-W4-01 … W4-05 | INTEGRATED, PENDING_QUALIFICATION | NOT_RECORDED | PRs #1065, #1116, #1119, #1125; T-IGX-233-A, 292-A, 294-A, 305-A | No production experience authority (default denies; Memory owner consent reserved); durable store not admitted as a Memory production provider; a failed publication is only logged; ADAS hooks exist (`AgentDesignHook` and dispatcher, PR #1180), no host consumer is recorded |
| AHE-W5-01 … W5-05 | INTEGRATED, PENDING_QUALIFICATION (optional in the W1 controller) | NOT_RECORDED | PRs #1064, #1116, #1119, #1125; T-IGX-232-A, 292-A, 294-A, 305-A | No host composition or production execution port; per-scenario measurements come from lab ports only; monetary bound reserved, not enforced on execution (ADAS admission refuses past known aggregate limits, `experiment_budget.py`; durable SQLite aggregate accounting, PR #1116); Execution remains the budget authority; W2 controller does not use W5 stopping or economics |
| AHE-W6-01 … W6-06 | INTEGRATED (consumed ports), PENDING_QUALIFICATION | NOT_RECORDED | PRs #1114, #1131; T-IGX-291-A, 300-A | No production activation; production Governance, Evaluation and Execution adapters and health source not wired; no host reads workspace overrides, calls canary routing or schedules the rollback monitor; registration not connected to the canonical agent registry; AHI and AHI-ADAS-90 obligations open; W2 candidates cannot be promoted; T-IGX-300-A review not recorded |
| AHE-W7-01 … W7-06 | PARTIAL (offline tooling, protocol proposal) | NOT_RECORDED | PR #1118, T-IGX-293-A; [protocol proposal](../../qualification/ahe_w7/W7_PROTOCOL_PROPOSAL.md) | Protocol, thresholds and cost not approved (Operator); no measured run; needs the root execution composition (R-11); decisions D1-D8 prepared, not decided ([package](../../qualification/ahe_w7/W7_DECISION_PACKAGE_D1_D8.md), PR #1319) |
| AHE-W8-01 … W8-05 | PARTIAL (AHE-side contracts and tooling) | NOT_RECORDED | PR #1124, T-IGX-330-A | Consumer owners; consumer wiring, measured W7 evidence, independent audit; gap list with owners in [W7 package §6](../../qualification/ahe_w7/W7_DECISION_PACKAGE_D1_D8.md) |

## 2. Gate status

| Gate | Status |
|---|---|
| AHE-G0 | ACCEPTED_WITH_HISTORICAL_WAIVER (revision 1.3) |
| AHE-G1 | ACCEPTED_SCOPED / EFFECTIVE_AFTER_AUTHORIZATION_AND_PREFLIGHT; evidence CLOSED (LAB) at formal W1 acceptance, 2026-12-14 |
| AHE-G2 | ACCEPTED (LAB), 2026-12-14; no production activation, promotion or trusted memory publication (OD-AHE-08) |
| AHE-G3 … AHE-G7 | No acceptance recorded (recorded as PLANNED in revision 1.3) |

G6/IIAC and freeze gates were not commissioned or reached for AHE.

## 3. Evidence

### 3.1 Code and tests at the observed SHA

Package `intergrax/runtime/adaptive/agent_design_search/`: search (W1 and W2 controllers, trials, composition, stores), selection (W3), experience (W4), stopping, accounting and economics (W5) and promotion (W6) modules. W7 tooling: `scripts/qualification/ahe_w7/`.

Added after the previous observation: W3 selection (PR #1063), W5 limits, stopping and economics (PR #1064), W4 experience (PR #1065) and W1 gap closure (PR #1069), all merged 2026-12-07. The `adas-tests` job passed on `5617c23b5` (588 passed, run 47859097078); the regression gate on `5617c23b5` failed in `governance-fast` and `evol-x-b4-preflight`.

Merged afterwards, also 2026-12-07: W6 (PRs #1114, #1131), W4/W5 durable stores (#1116), controller wiring (#1119, #1125), W7 tooling (#1118) and W2 (#1129, #1133). Independent review PASS is recorded in tickets T-IGX-291-A to 294-A, 305-A, 310-A, 311-A and 300-A (PASS @ `9181b7303`, recorded after this observation). A review PASS is not an acceptance. The four workflow runs listed for the observed SHA (boundary-gates, enterprise-debt-register, Enterprise audit, LLM adapters guard; runs 47899674985, 47899901628, 47899675260, 47899751278) completed as `startup_failure`; they give no test result.

### 3.2 Pull requests

| PR | Head → merge | Content |
|---|---|---|
| #814 | `88b8539255` → closed, not merged | W1-B01 candidate |
| #815 | `e8fac6e593` (head and recorded merge commit, 2026-11-30) | Held only four W1-B01 product files; `4cb2ce92d`, `eaa998906`, `db194a97a`, `de8a8f9e5` entered `development` through merge `d20a3eac1` |
| #819 | `f33abdd5ca` → `ab1abc1ed1` | W1 follow-up |
| #861 | `b67131ca9f` → `ee43a4b6f0` | W1 follow-up |
| #865 | `36b4b2f184` → `94096e2702` | AHE-0004 correction |
| #879 | `0a8c40523d` → `937c7bb999` | AHE-0005 |
| #887 | `538d3f5e25` → `f02947778a` | W1 follow-up |
| #891 | `86d4209d68` → `803f5a3ddf` | W1 follow-up |
| #896 | `fcf9169d34` → `0dfd6bb374` (2026-12-05) | W2-B01 |
| #911 | `a669ab0719` → `9a977c97e6` (2026-12-05) | Audit findings AUD-01–08, AUD-10 |
| #1319 | merged on `development` | W7 decision package D1-D8, proposal corrections, W8 gap list (documentation, tooling tests) |
| #1321 | merged on `development` (`c85c884a1`) | P16 current-state qualification of W1 and W2-B01 (documentation, replay script) |

Commits: W1-B01 `1a0b4500d`, `66af9c851`, `25886fb8f`, `02b5c837c`, `78de81efa`, `88b853925`; W1-B02/B03 `4cb2ce92d`, `3bf663a3a`, `1ef05e454`, `36d699858`, `eaa998906`, `db194a97a`, `de8a8f9e5`, `d20a3eac1`; W1-B05 documentation `2f3a84802`; W2-B01 `9cd949b95`, `7ef9d0611`, `cfa130817`, `28b4a9db8`, `fcf9169d3`; PR #911 `323957f5e`, `27b39b967`, `5d17dc1d4`, `e4829bcf3`, `f50ffdcca`, `272597e48`, `f83c7810c`, `9cb6a392d`.

**Later on `development`:** PR #1035 (head `ce8ee1b0f6`, merge `199e09db0`, 2026-12-07) makes `tenant_id` a required non-empty argument of `wire_adaptive_profile` (`intergrax/applications/_shared/adaptive_wiring.py`; previously defaulted) and updates `test_adaptive_apply_wave4`. It changes no ADAS package file and closes no AHE package.

### 3.3 Corrective reports (`coordination/adaptive-harness-evolution/`)

| Operation | Reported result | Open |
|---|---|---|
| AHE-0001 | COMPLETE, qualification only; `cfe60e39d0c3b11e446fc471b95a9513bc8ccfd0`; 19 passed | — |
| AHE-0002 | PARTIAL; `b29e56d2e70d047fe260bc3c4689b56d4a39d842`; 397 ADAS passed; wider module set 11 failed, 1051 passed, 7 skipped | Failures |
| AHE-0003 | Specification only | No report |
| AHE-0004 | PARTIAL (verifier PASS); `36b4b2f184f623f8b8d3a7dd1721bf9706525f2f`; 1573 passed, 7 skipped | CP01 pending; CP04 not met (merged before replay, PR #865); enterprise audit FAIL; certification pending |
| AHE-0005 | PARTIAL (candidate replay PASS); `0a8c40523d25e791cb4d35938cc0d36cc4681a36`; 425, 111 and 1062 passed, 7 skipped | CP04 FAIL (PR #879); regression CI and enterprise audit FAIL; certification pending; closes neither the witness gaps, AHE-W1-05 nor W1 |
| AHE-0006 | SPEC published; code integrated (PR #896) | REPORT not published; Operator decision D-9 pending: the SPEC requires a fresh-session verifier receipt on the exact candidate, CP02 and CP03 evidence and entry conditions that cannot be produced after the fact; R01-R04 replayed at the P16 SHA, exit 0 each, is not a verifier receipt ([current state §4](../../qualification/ahe_w1/W1_W2B01_CURRENT_STATE.md)); formal acceptance not confirmed |

Revision 1.3 stated that AHE-0004 had no report; a report exists at the observed SHA.

### 3.4 Tickets

| Ticket | Subject | Recorded state |
|---|---|---|
| T-IGX-093-A | W1-B01 | Approved 2026-11-27 |
| T-IGX-093-B | W1 integration | Approved 2026-11-28 |
| T-IGX-093-D | W1-B02/B03 | Approved 2026-11-28; claims no non-zero-cost provider admission |
| T-IGX-105-A | W2 plan | Approved 2026-12-04 |
| T-IGX-122-A | ADAS CI job | `plan_pending`, approval pending, although the job exists |
| T-IGX-132-A | W2-B01 | Approved 2026-12-04; `in_progress`; parent launch approval recorded open at start |
| T-IGX-135-A | Audit corrections | `plan_pending`, approval pending, although code is merged (PR #911) |

These states are reported as found and are not changed by this refactor.

### 3.5 CI results (GitHub Actions)

| Candidate | Regression gate | `adas-tests` job | Enterprise audit |
|---|---|---|---|
| PR #865, head `36b4b2f184` | success (run 47384356550) | not recorded here | **failure** (run 47384356623) |
| PR #879, head `0a8c40523d` | **failure** (run 47393022366) | not recorded here | **failure** (run 47393022245) |
| PR #911, head `a669ab0719` | success (run 47509129430; 5 jobs success, 12 skipped) | job 145640101209: 470 passed, 1 warning | success (run 47509129570) |
| PR #896, head `fcf9169d34` | success (run 47513655270; 5 jobs success, 12 skipped) | job 145654316407: 485 passed, 1 warning | success (run 47513655249) |
| PR #1046 audited head `5fb13e493b` (documentation only) | success (run 47821254204; 3 jobs success, 14 skipped) | job 146636044574: 485 passed, 1 warning, 11.90s; no ADAS test skipped | success (run 47821253837; 1 job success, 1 skipped) |

All seven workflows succeeded on the heads of PR #911, PR #896 and PR #1046. These later results do not change the earlier failures of PR #865 and PR #879, and none of them is a formal W1 or W2 qualification, certification or acceptance.

## 4. Product gaps

| ID | Gap |
|---|---|
| R-11 | No qualified real root execution composition owned by Execution implements the ADAS root execution port; only the protocol and test ports exist. Needed before W7; this is not a production activation requirement |
| G-W2 | Multi-candidate search, parallel trials, composition and composite verification are implemented (T-IGX-310-A, 311-A), not qualified |
| G-SC | ADAS dispatches per-scenario inputs to a port that supports it; no canonical root composition runs them (part of R-11) |
| G-EV | Objective and output texts are persisted and digest-verified; token counts are not re-derivable; baseline records are tenant-scoped only |
| G-AUD | AUD-08 is open (no executable witness found), AUD-09, AUD-11 and AUD-12 await disposition; AUD-13 is reduced to R-11. State: [T-IGX-230-A evidence](../../qualification/ahe_w1/W1_GAP_CLOSURE_EVIDENCE.md) |
| G-EXT | ADAS hooks exist (PR #1180); no production experience authority; promotion has no host wiring or production owner adapters |
| G-W345 | W3 and W5 are optional in the W1 controller only, not in the W2 controller; no host composition supplies accounting, trial history or economics |
| G-SF | Scaffold materialization deferred (D-2) |

Two gaps named in earlier planning are closed at the observed SHA: evaluation references are produced by real evaluation runs, and evidence bundles carry objective and dataset digests. Cancellation after the baseline keeps its reference and accounting.

## 5. Open qualification requirements

- Formal acceptance of AHE-W1-01 and of W1; independent behavioral acceptance (AHE-G2).
- Complete §5.30 witnesses.
- Disposition of the failing regression CI and enterprise audit results recorded by AHE-0004 and AHE-0005 (later successful runs, §3.5, are not that disposition).
- Acceptance of W2-B01. W2-B02 needs it **and** formal W1 acceptance; W2-B03 needs W2-B02 acceptance **and** formal W1 acceptance. The 2026-12-07 sequencing decision allowed implementation first; these remain closure conditions.
- The W2 plan also required F-AHE-05 batch reconciliation and recorded W1 judgements on witness and execution-port residuals before W2-B01; no record confirming them was found.
- W2-B01 entry required accepted AHE-0004. No acceptance of AHE-0004 was found (report PARTIAL, certification pending), yet W2-B01 is merged (PR #896).
- Gate-coverage accounting for the commits that entered through `d20a3eac1` remains open.
- CI/EQO residuals (IIAC, EVOL-X, NumPy consistency) remain explicit under `OD-DEVOS-DELIVERY-RESUME-01`.
- Independent certification of the W1 and W2 exits (authority: the Operator, see header).
- Independent qualification of W3, W4, W5 and W6.
- STATE-X closed-world gate: T-IGX-300-A reports `sqlite_experience_store.py` as an unclassified durable mechanism; not rechecked here.
- Green regression gate and enterprise audit on a certification SHA.
- Of the six test failures in the decision package §5, the three adaptive ones were repaired (PR #1108, T-IGX-280-A); the three execution budget ones have no recorded repair and were not rerun here.
- LAB evidence only; nothing is STRICT or PRODUCT qualified.

## 6. External dependencies

| Dependency | Owner | Needed for |
|---|---|---|
| Root execution composition | Execution | W7 |
| Canonical aggregate budget accounting (an ADAS SQLite implementation and budget guard exist; price source and Execution authority missing) | Execution and cost governance | W5 |
| Trusted experience publication and admission of the durable store | Memory | W4 |
| AHI-PROMOTION-AUTHORITY-INTEGRITY, AHI-EVIDENCE-QUALIFICATION-INTEGRITY, AHI-ACTIVATION-CONSISTENCY-INTEGRITY (`ACCEPTED / PLANNED`) | AHI | W6 |
| Production approval adapter and promotion authority | Governance | W6 |
| Consumer wiring and acceptance (no consumer wired; Intelligence II-W7-01..06, Scenario Factory) | Intelligence, scenario owners | W8 |

## 7. Historical noncompliances and open findings

| Item | State |
|---|---|
| F-AHE-01 | HISTORICAL_NONCOMPLIANCE_ACCEPTED_BY_OPERATOR for three commits only; the historical publication FAIL stands |
| F-AHE-02, F-AHE-04, F-AHE-07 | RESOLVED |
| F-AHE-03, F-AHE-06 | RESOLVED_ARCHITECTURE_ONLY |
| F-AHE-05 | Scoped exceptions only; other phases pending |
| F-AHE-08 | Paired-publication exception approved; formal reconciliation NOT_CLOSED |
| Commit `96079e5459e19fe7160735f1ceae82c579372bb3` | HISTORICAL_METADATA_NONCOMPLIANCE / DISPOSITION_PENDING |
| W1-B01-D candidate receipt | NOT_CLOSED |
| PR #865, PR #879 merged before required replay | Recorded as not met / FAIL |
| Gate coverage of commits entered through `d20a3eac1` | Open |
| W2-B01 merged without a found AHE-0004 acceptance | Open |

Source wording and full records: [historical records](AHE_HISTORICAL_RECORDS.md).
