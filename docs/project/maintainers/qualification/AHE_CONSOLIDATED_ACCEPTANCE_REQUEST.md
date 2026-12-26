# Adaptive Harness - consolidated acceptance request

For the accepting authority. Basis: `AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md`, qualification SHA `8fb79b51f5b16b7196dc2535acaa848036e61152`, LAB scope. No decision is recorded here; recommendations are not decisions.

Open before any acceptance is final: the conclusion of CI run `52000869718` including `adas-tests` (______).

## 1. W2-CERT - recommended: ACCEPT (PASS_WITH_FINDINGS)

Decisions D-W2-1 to D-W2-9 are in `ahe_w2/AHS_W2_09_FORMAL_ACCEPTANCE_REQUEST.md` and are not repeated. They now apply at the qualification SHA, with these changes:

| Item | Recommendation | Change since the earlier request | Decision |
|---|---|---|---|
| D-W2-1..5 | ACCEPT | W2-02, -03, -05 judged again; W2-01, -04 carried | ______ |
| D-W2-6 | record the witness (mechanism only) | a composite can also win on cost | ______ |
| D-W2-7 | note outcome B and the deferral | none | ______ |
| D-W2-8 | re-check before accepting | "no audited path changed" must be restated: scripts and `pyproject.toml` changed after `d4f55a40f6`; nothing in those paths changed after `a2badba478` | ______ |
| D-W2-9 | record the W2 part, conditional on D-W2-1..8 | G3 is now recommended | ______ |

Consequence of ACCEPT: the W2 exit is certified; no ADAS phase closes by this.

## 2. AHE-G3 - recommended: ACCEPT (PASS_WITH_FINDINGS)

Basis: the earlier W3-03 accounting failure (B-1) is closed; M-1, M-2, M-3 are closed. Note N-2.
Consequence: G3 and AHE-W3-01..04 are recorded for LAB.
Decision: ______

## 3. AHE-G4 - recommended: DO NOT RECORD

Basis: W4-04 asks for a measured effect and no safety or mandatory-criterion regression; the recorded comparison shows an effect and one adversarial regression (B-2). The other W4 and all W5 clauses are acceptable with findings.
Consequence: G4 stays open. Options: (a) the specification authority rules on the reading or accepts a recorded deviation, a reserved decision; (b) change the mechanism and report a newly registered comparison whatever it shows. Reviewer's recommendation: (b).
Decision: ______

## 4. AHE-G5 - recommended: ACCEPT for LAB (PASS_WITH_FINDINGS)

Basis: a LAB shadow execution now exists (B-3 closed). Open: M-5 (store methods without caller identity, no host composes promotion or data lifecycle; deferrals D-1, D-3), N-3. AHS-XP-04..07 were not judged as separate items. Whether G5 may be recorded while G4 is open is the authority's decision.
Consequence: production activation stays prohibited.
Decision: ______

## 5. Isolation verdict (AHS-W6-06) - recommended: ACCEPT for LAB

Basis: report section 6, with M-5 and m-5. It is not a production isolation or AHI-ADAS-90 closure claim; independent security review of checklist 90.9 is deferred (D-7).
Consequence: production activation stays prohibited.
Decision: ______

## 6. Publication condition

Merge `development`, re-pin the compatibility inventory, record the removed schema version constant, and check the merged SHA selectively (M-6).
Decision: ______
