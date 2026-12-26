# Adaptive Harness - consolidated acceptance request

For the accepting authority. Basis: `AHE_CONSOLIDATED_QUALIFICATION_REPORT.md`, qualification SHA `a2badba478f02186ac3c3cd7ee0fe6ad14ef6969`, LAB scope. No decision is recorded here; recommendations are not decisions.

Open before any acceptance is final: the `adas-tests` CI run id on the SHA (______), and the owed red runs (M-4).

## 1. W2-CERT - recommended: ACCEPT (PASS_WITH_FINDINGS)

Decisions D-W2-1 to D-W2-9 are in `ahe_w2/AHS_W2_09_FORMAL_ACCEPTANCE_REQUEST.md` and are not repeated. They now apply at the qualification SHA, with these changes:

| Item | Recommendation | Change since the earlier request | Decision |
|---|---|---|---|
| D-W2-1..5 | ACCEPT | W2-01, -02, -03, -05 re-checked at the new SHA; W2-04 carried | ______ |
| D-W2-6 | record the witness (mechanism only) | a composite can now also win on cost | ______ |
| D-W2-7 | note outcome B and the deferral | none | ______ |
| D-W2-8 | re-check before accepting | premise "no audited path changed" must be restated: scripts and `pyproject.toml` changed | ______ |
| D-W2-9 | record the W2 part, conditional on D-W2-1..8 | G3 itself is not recommended | ______ |

Consequence of ACCEPT: the W2 exit is certified; no ADAS phase closes by this.

## 2. AHE-G3 - recommended: DO NOT RECORD

Basis: both roadmap exit criteria are met, but W3-03 "assessment consumption appears in the accounting" fails on the production path (B-1). AHE-W3-01, -04 are acceptable; W3-02 is acceptable only with M-2 noted; W3-03 is not.
Consequence: a bounded repair and selective re-verification, then this gate alone is presented again.
Decision: ______

## 3. AHE-G4 - recommended: DO NOT RECORD

Basis: B-1 (aggregate limit, W5-01) and B-2 (no measured experience effect, W4-04). Acceptable now: W4-01, -02, -03, -05, W5-02, -04; W5-03 with M-1 and W5-05 with B-1 noted. Not acceptable: W4-04, W5-01.
Consequence: repair B-1, produce the B-2 comparison. Alternative for the authority: change the W4-04 Acceptance so the measurement belongs to W7 (a requirement change, not recommended by the reviewer).
Decision: ______

## 4. AHE-G5 - recommended: DO NOT RECORD

Basis: B-3, no candidate is executed in shadow. W6-01, -02, -04, -05 and the isolation verdict are acceptable for LAB with M-5.
Consequence: deliver a LAB shadow harness and re-verify W6-03. Alternative: rule that registration plus the attested zero-effects gate satisfies W6-03; the recommendation then becomes ACCEPT (LAB).
Decision: ______

## 5. Isolation verdict (AHS-W6-06) - recommended: ACCEPT for LAB

Basis: report section 7, with M-5, m-3, m-5. It is not a production isolation or AHI-ADAS-90 closure claim; a human security review of checklist 90.9 may be required.
Consequence: production activation stays prohibited.
Decision: ______

## 6. Publication condition

The 7 compatibility pin failures are a correct re-pin at publication only if it lands before merge and records the removed schema version constant (M-6).
Decision: ______
