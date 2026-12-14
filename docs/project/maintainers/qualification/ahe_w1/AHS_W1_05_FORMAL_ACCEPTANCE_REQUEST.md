# AHS-W1-05: formal acceptance decision request (W1, LAB scope)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W1-05; contract C-DEC; evidence V-DEC).
Certification report: `AHS_W1_05_W1_CERTIFICATION_REPORT.md` (same directory), W1-CERT SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, tree `8978dc5526402ba1728f4deb8897f2d31c29df5a`.

This is a request to the Operator (certification authority for W1 per the execution register header; acceptance authority per C-DEC). It records no decision. Every "Decision" field below is blank and is filled only by the Operator. Nothing here is a STRICT or PRODUCT qualification; every item is LAB scope. The auditor who wrote the report implemented no W1 code.

Overall certification verdict (report section 1): PASS_WITH_FINDINGS. The REG section 5 enterprise-audit condition (AUD-09) is not met by direct evidence on W1-CERT (report section 6); that is the one open precondition the recommendations below depend on.

## Decision items

### D-ACC-1 Formal acceptance of AHE-W1-01 (contracts and archive foundation), LAB scope

- Recommendation: ACCEPT (LAB).
- Basis: report package verdict for AHE-W1-01 (PASS_WITH_FINDINGS). Executed contract, in-memory archive and SQLite archive tests and the import-without-side-effects witness are green at W1-CERT.
- Consequence of ACCEPT: AHE-W1-01 moves from INTEGRATED, PENDING_QUALIFICATION to ACCEPTED (LAB) in the register. Closes the register note "formal acceptance of AHE-W1-01 mandatory before W1 closure" for the behavior; F-AHE-05 and F-AHE-08 stay as recorded.
- Consequence of REJECT or no record: W1 stays PENDING_QUALIFICATION; AHS-W1-06 cannot carry a W1 acceptance.
- Blocking conditions: none in code. F-AHE-05 and F-AHE-08 (historical, settlement reserved, W1D-3) are open; the position statement `AHS_W1_04_HISTORICAL_FINDING_POSITION.md` says they are not preconditions of W1, but the register lists them next to AHE-W1-01. The Operator may accept with a recorded scoped exception.
- Decision: D-ACC-1: ACCEPTED (LAB). [2026-12-14, the Operator (also as Architect and owner of the Execution, Memory, AHI and Governance domains), binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, LAB scope; cites this request and `AHS_W1_05_W1_CERTIFICATION_REPORT.md`; answer "Accept recommendations"]

### D-ACC-2 Formal acceptance of AHE-W1-02 (baseline and candidate proposal), LAB scope

- Recommendation: ACCEPT (LAB).
- Basis: report package verdict PASS. Static-gate, invalid-configuration and failure-is-explicit witnesses green.
- Consequence of ACCEPT: AHE-W1-02 becomes ACCEPTED (LAB). Consequence of REJECT: as D-ACC-1.
- Blocking conditions: none.
- Decision: D-ACC-2: ACCEPTED (LAB). [2026-12-14, the Operator (also as Architect and owner of the Execution, Memory, AHI and Governance domains), binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, LAB scope; cites this request and `AHS_W1_05_W1_CERTIFICATION_REPORT.md`; answer "Accept recommendations"]

### D-ACC-3 Formal acceptance of AHE-W1-03 (experimentation and Execution integration), LAB scope

- Recommendation: ACCEPT (LAB), together with the W1D-7 judgement of the report (the test-owned execution port is sufficient for W1 LAB; the Execution-owned production port is mandatory before W7).
- Basis: report package verdict PASS_WITH_FINDINGS. The matrix witnesses drive the loop through the test-owned root port seam (R-11).
- Consequence of ACCEPT: AHE-W1-03 becomes ACCEPTED (LAB) with R-11 recorded as a W7 precondition, not a W1 one. Consequence of REJECT: the Operator requires the Execution-owned port qualification (AHS-XP-01) before W1 acceptance; W1 closure and W2 closure wait for it.
- Blocking conditions: none for LAB. R-11 and AUD-13 stay open for W7.
- Decision: D-ACC-3: ACCEPTED (LAB), together with the W1D-7 judgement: the test-owned execution port is sufficient for W1 LAB; the Execution-owned production port is mandatory before W7 (R-11). [2026-12-14, the Operator (also as Architect and owner of the Execution, Memory, AHI and Governance domains), binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, LAB scope; cites this request and `AHS_W1_05_W1_CERTIFICATION_REPORT.md`; answer "Accept recommendations"]

### D-ACC-4 Formal acceptance of AHE-W1-04 (comparative evaluation and selection), LAB scope

- Recommendation: ACCEPT (LAB).
- Basis: report package verdict PASS_WITH_FINDINGS. Selection, retain, abstain and missing-evidence witnesses are green. Finding: token counts are not re-derivable (G-EV); owned by AHS-XP-02.
- Consequence of ACCEPT: AHE-W1-04 becomes ACCEPTED (LAB); G-EV stays open. Consequence of REJECT: as D-ACC-1.
- Blocking conditions: none.
- Decision: D-ACC-4: ACCEPTED (LAB); G-EV stays open. [2026-12-14, the Operator (also as Architect and owner of the Execution, Memory, AHI and Governance domains), binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, LAB scope; cites this request and `AHS_W1_05_W1_CERTIFICATION_REPORT.md`; answer "Accept recommendations"]

### D-ACC-5 Formal acceptance of AHE-W1-05 (end-to-end loop qualification), LAB scope

- Recommendation: ACCEPT (LAB) only after the REG section 5 enterprise audit condition is settled (see D-ACC-6 blocking conditions); otherwise DEFER this item.
- Basis: report package verdict PASS_WITH_FINDINGS. All 62 distinct witness nodes of the matrix passed at W1-CERT.
- Consequence of ACCEPT: AHE-W1-05 becomes ACCEPTED (LAB). Consequence of DEFER: the other four packages may still be accepted; W1 stays open.
- Blocking conditions: AUD-09 (enterprise audit on the certification SHA, see report section 6); AUD-08 product pyright residual (11 errors, typing-only, baselined, not growing); AUD-11 and AUD-12 historical dispositions (W1D-4, W1D-5).
- Decision: D-ACC-5: ACCEPTED (LAB). [2026-12-14, the Operator (also as Architect and owner of the Execution, Memory, AHI and Governance domains), binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, LAB scope; cites this request and `AHS_W1_05_W1_CERTIFICATION_REPORT.md`; answer "Accept recommendations"]

### D-ACC-6 AHE-G1 evidence closure, LAB scope

- Recommendation: CLOSE, conditional on D-ACC-1..5 all ACCEPT and on the enterprise-audit condition (see below).
- Basis: RM section 13: AHE-G1 evidence closes only at formal W1 acceptance.
- Consequence of CLOSE: register AHE-G1 becomes closed (LAB). Consequence of no closure: AHE-G1 stays ACCEPTED_SCOPED; W2-B02 and W2-B03 closure conditions that cite formal W1 acceptance stay unmet.
- Blocking conditions: every accepted item above; the enterprise-audit condition of REG section 5; the unresolved W1Q decisions W1D-2 (W2-B01), W1D-3 (F-AHE-05/08), W1D-4 (AUD-11), W1D-5 (AUD-12), W1D-8 (ticket housekeeping), W1D-9 (AHE-0006 REPORT). The Operator may record each as a scoped exception or disposition in the same decision; this auditor does not.
- Decision: D-ACC-6: AHE-G1 evidence CLOSED (LAB). W1D-2..W1D-5, W1D-8 and W1D-9 are non-blocking for this acceptance; they remain historical proposals listed in `AHS_W1_04_HISTORICAL_FINDING_POSITION.md` and are not decided here. [2026-12-14, the Operator (also as Architect and owner of the Execution, Memory, AHI and Governance domains), binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, LAB scope; cites this request and `AHS_W1_05_W1_CERTIFICATION_REPORT.md`; answer "Accept recommendations"]

### D-ACC-7 AHE-G2 acceptance (executable bounded LAB adaptive loop), LAB scope

- Recommendation: ACCEPT (LAB) when D-ACC-1..5 are accepted.
- Basis: the complete baseline, propose, probe, select loop was exercised by the witness matrix (positive row plus N01..N10) with no external effects (witness `test_positive_and_negative_loops_open_no_external_connection` passed). The result qualifies the mechanism and composition only; it does not prove intelligent adaptation (RM section 9).
- Consequence of ACCEPT: AHE-G2 recorded as accepted (LAB); no production activation, promotion or trusted memory publication follows (OD-AHE-08). Consequence of no acceptance: G2 stays "no acceptance recorded".
- Blocking conditions: as D-ACC-6.
- Decision: D-ACC-7: AHE-G2 ACCEPTED (LAB). No production activation, no promotion and no trusted memory publication (OD-AHE-08). [2026-12-14, the Operator (also as Architect and owner of the Execution, Memory, AHI and Governance domains), binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, LAB scope; cites this request and `AHS_W1_05_W1_CERTIFICATION_REPORT.md`; answer "Accept recommendations"]

## Enterprise-audit condition (REG section 5, AUD-09)

See the report, section 6, for the evidence and the gap. The Operator decides whether the evidence there satisfies "green regression gate and enterprise audit on a certification SHA", or orders an enterprise-audit run on W1-CERT (or on a later certification SHA). This auditor did not dispatch any workflow.

- Options: (a) accept the evidence in report section 6 as the condition; (b) order a dispatch of the enterprise audit on the certification SHA and re-certify on its result; (c) re-certify on a later development SHA that has both a green push Regression gate and a push enterprise-audit run.
- Recommendation: (b) for a strict reading (dispatch `enterprise-audit` mode FAST and record the result; a dispatch is a workflow action the auditor did not take), or (a) if the Operator accepts the indirect parent-SHA evidence (green push audit on `e8d67040e`, diff to W1-CERT outside every audited path, local L1-L3 green, local FAST CLI not completed). The condition is not met by direct evidence on W1-CERT.
- Decision: Option (a) for the enterprise-audit condition (REG section 5, AUD-09). The indirect evidence is accepted: a green push enterprise audit on the parent `e8d67040e`, and the diff from it to `cf0c61d6d` touches no audited path. [2026-12-14, the Operator (also as Architect and owner of the Execution, Memory, AHI and Governance domains), binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, LAB scope; cites this request and `AHS_W1_05_W1_CERTIFICATION_REPORT.md`; answer "Accept recommendations"]

## Record format for the Operator's decision

State per item the chosen option, the date, the authority, the binding SHA `cf0c61d6d2697d0711f81437c2c8c1b599a693e4` and "LAB scope". The AHS-W1-06 criterion is met only by a record that states ACCEPTED per item and cites this request and the report.
