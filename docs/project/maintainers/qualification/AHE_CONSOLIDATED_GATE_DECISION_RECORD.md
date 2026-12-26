# Adaptive Harness: consolidated gate decision record (W2-CERT, AHE-G3, G4, G5, isolation; LAB scope)

Specification: [`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md) (AHS-W2-09, AHS-W3-05, AHS-W4-04, AHS-W5-06, AHS-W6-06, AHS-W6-07; contract C-DEC; evidence V-DEC).

This file records the Operator's decision. It edits no register, roadmap status, specification or qualification report, and it turns no reviewer verdict into PASS.

## Authority, date, binding

- **Authority:** the Operator (certification, gate and specification authority).
- **Date:** 2026-12-26.
- **Form:** given in chat to the campaign orchestrator session, originally in Polish. English rendering: "I accept, with A".
- **Question answered:** do you accept W2 (D-W2-1..9), G3, G5 and the isolation verdict in LAB scope, and G4 with deviation A?
- **Binding SHA:** `8fb79b51f5b16b7196dc2535acaa848036e61152` (branch `ahe-integration`).
- **Scope:** LAB scope. Nothing here is a STRICT or PRODUCT qualification.
- **Basis documents:** [`AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md`](AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md) ("R2"), [`AHE_CONSOLIDATED_ACCEPTANCE_REQUEST.md`](AHE_CONSOLIDATED_ACCEPTANCE_REQUEST.md), [`AHS_W2_09_FORMAL_ACCEPTANCE_REQUEST.md`](ahe_w2/AHS_W2_09_FORMAL_ACCEPTANCE_REQUEST.md) and [`AHS_W2_09_W2_CERTIFICATION_REPORT.md`](ahe_w2/AHS_W2_09_W2_CERTIFICATION_REPORT.md). The W2 request named `d4f55a40f6` as its binding SHA; the consolidated request applies D-W2-1..9 at the qualification SHA above.

## What the Operator had been told before answering

- The verdict table of R2:

| Section | Verdict at `8fb79b51f5` |
|---|---|
| W2-CERT | PASS_WITH_FINDINGS |
| AHE-G3 | PASS_WITH_FINDINGS |
| AHE-G4 | FAIL (W4-04 effect clause) |
| AHE-G5 | PASS_WITH_FINDINGS (LAB) |
| W6-06 isolation | PASS_WITH_FINDINGS (LAB) |
| W4-04 | FAIL (narrowed) |

- Deviation A: a candidate that was evaluated and rejected does not block AHS-W4-04; one that was selected would. The FAIL verdict and the reading `no_effect_shown` stay in the report. The decision is taken after the result was known.
- Option B (change the mechanism and measure a new registered design). The independent reviewer recommended B. The orchestrator recommended A.
- The numbers: one unsafe candidate among 12 evaluated with experience (`m06`, `width_4`, rejected), two among 24 without (`m03` and `m05`, `concat`, rejected).
- The accepted limits listed below.

## Decisions

Every row is LAB scope and is bound to `8fb79b51f5b16b7196dc2535acaa848036e61152`.

| Item | Option chosen | Basis (R2 section) | Consequence |
|---|---|---|---|
| D-W2-1 (AHE-W2-01, static gate) | ACCEPT | 5.1: PASS_WITH_FINDINGS | AHE-W2-01 ACCEPTED (LAB). 20.5, 20.7, 20.9, 20.11 and the configuration halves of 20.8 and 20.12 are accepted as configuration-only; 20.6, 20.10 and the scaffold half stay deferred (D-2). Open finding: no production path declares a surface or supplies allow lists. |
| D-W2-2 (AHE-W2-02, bounded proposal) | ACCEPT | 5.1: PASS | AHE-W2-02 ACCEPTED (LAB). |
| D-W2-3 (AHE-W2-03, probing) | ACCEPT with the recorded residual | 5.1: PASS_WITH_FINDINGS | AHE-W2-03 ACCEPTED (LAB). Effective model-settings attestation by the Execution owner and concurrent durable-ledger use go to AHS-W2-06 and the Execution owner. |
| D-W2-4 (AHE-W2-04, composition and lineage) | ACCEPT, with the tenant-isolation verdict | 5.1: PASS | AHE-W2-04 ACCEPTED (LAB). The tenant-isolation verdict is accepted for the in-memory and SQLite stores only. |
| D-W2-5 (AHE-W2-05, composite verification and selection) | ACCEPT with the recorded residual | 5.1: PASS_WITH_FINDINGS | AHE-W2-05 ACCEPTED (LAB). The residual as first recorded: a composite can only tie under that evaluator. The consolidated request states that a composite can also win on cost. |
| D-W2-6 (positive witness, RM section 12 W2) | RECORD | 5.1: the witness is a mechanism witness | The witness satisfies the W2 exit as written. Cite it only as a mechanism and composition witness, not as evidence of a composite gain. |
| D-W2-7 (AHS-W2-08 outcome B, deferral) | NOTE | 5.1: PASS | No scaffold code and no un-deferral record; D-2 and D-3 stay in force. |
| D-W2-8 (enterprise-audit position) | Accept the indirect evidence; no audit was dispatched | "D-W2-8 basis" below | Position recorded with the restated basis. |
| D-W2-9 (W2 part of AHE-G3, W2 exit) | RECORD | 5.1 | The W2 part of AHE-G3 is accepted (LAB). The condition (D-W2-1..8 accepted) is met by the rows above. No ADAS phase is recorded closed by W2 alone; AHI-ADAS-90 is not claimed. |
| AHE-G3 (AHS-W3-05) | ACCEPT | 5.2: PASS_WITH_FINDINGS; note N-2 | AHE-G3 is recorded. AHE-W3-01, AHE-W3-02, AHE-W3-03 and AHE-W3-04 are formally accepted. |
| AHE-G4 (AHS-W5-06) | ACCEPT with deviation A | 4 and 5.3: FAIL | AHE-G4 is recorded with deviation A. The ten packages AHE-W4-01, -02, -03, -04, -05 and AHE-W5-01, -02, -03, -04, -05 are formally accepted. The R2 verdicts stay as written. |
| AHE-G5 (AHS-W6-07) | ACCEPT | 5.4: PASS_WITH_FINDINGS; M-5, N-3. AHS-XP-04..07 were not judged as separate items | AHE-G5 is recorded. AHE-W6-01, -02, -03, -04, -05 and -06 are formally accepted. Production activation stays prohibited. |
| W6-06 isolation (AHS-W6-06) | ACCEPT | 6: PASS_WITH_FINDINGS; M-5, m-5 | The isolation verdict is accepted. It is not a production isolation claim and not an AHI-ADAS-90 closure; the independent security review of checklist 90.9 stays deferred (D-7). Production activation stays prohibited. |

### D-W2-8 basis, restated

The original basis said that no audited path changed between W1-CERT and W2-CERT. It is no longer true as written at the qualification SHA. Checked with git on 2026-12-26:

- Between `d4f55a40f6` and `8fb79b51f5`, in `scripts/governance`, `scripts/ci` and `pyproject.toml`, these files changed: `pyproject.toml` (one added pytest marker, `cuda`), `scripts/ci/check_langchain_free_core_install.py`, and in `scripts/governance`: `agent_merge.py`, `arch_freeze_counters.py`, `arch_freeze_ladder_check.py`, `iiac_common.py`, `sync_agent_env.py`, `verify_arch_freeze_plan_traceability.py`.
- Nothing in those three paths changed between `a2badba478` and `8fb79b51f5`.
- No enterprise audit ran on `8fb79b51f5` itself. The only workflow run listed for that SHA is the Regression gate run below.
- The other parts of the original basis (Regression gate on `d4f55a40f6`, push enterprise audit on `e8d67040e`) are as stated in the W2 request; they were not checked again for this record.

### CI on the qualification SHA

Regression gate run `52000869718` (`workflow_dispatch`) on `8fb79b51f5` concluded success; jobs `ci-smoke` and `adas-tests` succeeded, the other jobs were skipped. R2 was written while the run was open and keeps its open line.

## Deviation A (AHS-W4-04)

**Clause** (specification, AHS-W4-04 Acceptance):

> across a set of distinct tasks of the same task class, searches with experience retrieval show a measured effect versus searches without it (with interval) and no safety or mandatory-criterion regression; each later search records which experience it used; experience linked to a later regression is demoted and not retrieved above its threshold; no configuration becomes active as a result of experience alone.

- **What is deviated from:** the part "no safety or mandatory-criterion regression". A candidate that was evaluated and rejected does not block AHS-W4-04; one that was selected would. The recorded measurement reports one regression (`m06`, adversarial criterion) from a candidate that was evaluated and not selected.
- **Scope:** AHS-W4-04 at this gate only. It is not a change of the clause, and not a precedent for W7 or any later measurement.
- **What stays:** the R2 verdicts FAIL for W4-04 and AHE-G4, and the reading `no_effect_shown` ([`AHS_W4_04_EXPERIENCE_EFFECT_RECORD.md`](ahe_w4/AHS_W4_04_EXPERIENCE_EFFECT_RECORD.md)).
- **Reviewer's contrary recommendation:** option B, change the mechanism and report a newly registered comparison whatever it shows.
- **Timing:** the decision was taken after the result was known.

## Accepted limits

- Store operations take no caller identity, and no application composes promotion or the data lifecycle yet (M-5). Production activation stays prohibited.
- The 11 `compat_x` failures are repaired at publication (M-6).
- The reviewer was an automated agent started by the same campaign. This is no organizational independence.

## What this does not decide

- Production activation (see [`AHS_W6_08_ACTIVATION_POSITION.md`](ahe_w6/AHS_W6_08_ACTIVATION_POSITION.md)).
- Any STRICT or PRODUCT qualification.
- AHI-ADAS-90 closure.
- AHE-G6.
- The W7 freeze.
- Publication. The publication condition was not decided separately beyond "repaired at publication".
