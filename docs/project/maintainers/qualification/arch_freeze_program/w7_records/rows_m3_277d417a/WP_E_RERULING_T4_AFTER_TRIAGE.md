# WP-E: section 7.6 check and rulings at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P327)

Recorded from the independent row auditor's reply (item id in the title). Read at `43f6b098d5`; nothing committed, no tests run.

| Row | Verdict at T4 |
| --- | --- |
| FRZ-HRN-02 | **NOT DETERMINABLE, class P.** One records-only paragraph remains. |
| FRZ-HRN-08 | **FAIL, High.** This changes my last ruling (NOT DETERMINABLE, class O). |

WP-E total: 26 PASS, 1 not determinable, 1 FAIL.

## Section 7.6: confirmed
- The text matches what I asked for, and the change to the records file is 8 added lines.
- The T3 verdict file is byte-identical to mine (sha256 `7f6cbcf2…b775b`, same blob as at `718d0d3c7e`).
- The four Row paragraphs rendering as one is cosmetic and needs no change.

Both conditions I set for HRN-02 are met. The triage came after them and is new evidence.

## FRZ-HRN-02
Section 7 reports row R (RAG / search) as ENTERPRISE QUALIFIED and does not mention the confirmed cross-tenant read on that row's tool path. Its individual sentences are true, because they are limited to the vector store layer. A repeated A-Z audit that omits a confirmed High finding is still incomplete.

**Append this; the writer provides it, no new pin:**

> ### 7.7 Confirmed finding after this scorecard (AFS-W7-05-P326)
> Row R, tool path: `rag.retrieve` takes the tenant from its tool argument and does not consult the run's tenant (`tools/providers/rag/service.py:66-80`); with `integration_profile` wired, a vector store manager is built for the requested tenant (`scope.py:65-97`). Confirmed by probe in `rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md`, severity High; reachability on a shipped host is a static reading. The ENTERPRISE QUALIFIED classification in 7.1 is that of the certification and is not re-affirmed for the row R tool path or for row Z tenant isolation. The statement "IN-SCOPE BLOCKER 0" in certification section 16 does not hold at this SHA. FRZ-TEN-04 and FRZ-TEN-11 carry the defect.
> Row G: the same record confirms the sandbox fallback of 7.6 by reading (severity Low); it found no shipped path to it.

With that paragraph in place verbatim, HRN-02 is **PASS**. The row asks for the audit to be repeated and reported truthfully; the defect itself is carried by the TEN rows and HRN-08. A product fix needs a new pin, and the scorecard must then be repeated or carried there.

## FRZ-HRN-08
The row says no PARTIAL, GAP or TARGET remains in frozen scope. A confirmed cross-tenant read is a gap, and no decision covers it. OD-AF-82 point 3 reaches only the hook points and composition entries.

- **Severity:** High.
- **Cause:** the RAG tool does not bind the tenant to the run.
- **Location:** `intergrax/tools/providers/rag/service.py:66-80` and `scope.py:65-97`, which I read myself. The probe is the triage auditor's.
- **To clear it:** a product fix with a negative test, at a new pin.

My earlier items are unaffected. The RESIDUAL items with authority stand, and neither Operator answer below is presumed; neither would lift this FAIL.

## Row G and the two Operator questions
- **Row G reading:** unchanged and confirmed. The triage adds that the fallback allows only `echo`, `write_file`, `read_file` and `list_files`. My search agrees that nothing in non-test Python calls `build_acp_session_host_from_harness`.
- **Sandbox path (pending):** my recommendation changes. A probe is no longer needed before asking; I recommend accepting it as a recorded limitation, with no new pin. It could also be fixed in the same new pin as the tenant defect.
- **EX-L-10 (pending):** unchanged.

## Not verified
- I ran no probe and did not repeat the triage auditor's.
- Which shipped host and profile meet the tenant conditions.
- The same argument pattern in `rag.ingest_document`, index lifecycle and graph maintenance.
- Whether any INV-1..34 text claims tenant isolation on this path, which would affect HRN-01. I saw no such invariant by name in the certification table, but did not read all 34.
- The other verdict files and re-ruling records published in the same commit.

DONE: HRN-02 is NOT DETERMINABLE (P) until section 7.7 is appended verbatim, then PASS; HRN-08 is FAIL (High, RAG tool tenant not bound to the run), which needs a product fix and a new pin.
