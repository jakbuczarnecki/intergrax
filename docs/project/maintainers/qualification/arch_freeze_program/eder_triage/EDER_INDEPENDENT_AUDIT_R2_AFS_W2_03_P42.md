# EDER independent audit record: R2 closure reading P32, P33, P34 (AFS-W2-03, record P42-B)

## Auditor and revision

- Auditor kind: three independent read-only AI agents (sub-agents) reading closure evidence only, no test run: P32 `abdcc38473a4fcff5` (42 rows), P33 `a16aac1f463585c4a` (46 rows), P34 `a6a3a7ff44f9ec0db` (45 rows). They are not the authors of the audited rows. Model identity and prompts are not recorded.
- Audited SHA as given in the source: `85521d1e9` (abbreviated). The source notes that register RM line numbers are 2-3 behind head and must be corrected; RM = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`.
- Source: scratch file `R2_RESULTS.md` with the input cards `r2a.md`, `r2b.md`, `r2c.md`. "FC" in the source means fix confirmed. This record reproduces the classes of the source; no row verdict is changed.
- Row ids are shown in full. This record edits no register row, closes no row and changes no count.

## Counts

| Class | Rows |
|---|---|
| CLOSABLE (fix confirmed, audit not needed, closure possible) | 5 |
| FC, audit tbd, reader says audit not needed | 63 (P32 14, P33 34, P34 15) |
| FC, audit needed (sent to the independent audit waves, see the P36 and P37 records) | 36 (P32 15, P33 5, P34 16) |
| NOT CONFIRMED | 29 |
| Total | 133 (= 42 + 46 + 45) |

## NOT CONFIRMED (29): what is missing

| Row | Verdict | Evidence path:line | Condition or limit (what is missing) |
|---|---|---|---|
| D-0012 | NOT CONFIRMED | CL:313; GAP:26 "unset" | text only, agent can fix |
| D-0102 | NOT CONFIRMED | MCP_SERVER_X_GAP_REGISTER.md:25,26,44 | stale text (audit also due); text only |
| D-0103 | NOT CONFIRMED | MCP_SERVER_X_GAP_REGISTER.md:25,26,44 | same as D-0102 |
| D-0106 | NOT CONFIRMED | MCP_SERVER_X_GAP_REGISTER.md:25,26,44 | same as D-0102 |
| D-0234 | NOT CONFIRMED | RM:449, RM:2084 | "GOV-X2 remains future"; text only |
| F-0011 | NOT CONFIRMED | RM:335, RM:482, RM:491, RM:2110, RM:2113, RM:2117 | text only |
| F-0013 | NOT CONFIRMED | RM:306-330 | registry covers few of 31 ids; text only |
| F-0014 | NOT CONFIRMED | RM:337-354 | text only |
| F-0018 | NOT CONFIRMED | RM:335; HIST04_FINDINGS_AND_RESIDUALS.json:253-260 | text only |
| F-0027 | NOT CONFIRMED | RM:574 | closure sentence in description column; text only |
| F-0040 | NOT CONFIRMED | AW_7C_A2 record:1117-1119 (file not named in the source) | text only |
| F-0041 | NOT CONFIRMED | RM:2021, RM:2042 | shared SHA 324ad07d6 unexplained; text only |
| F-0086 | NOT CONFIRMED | CL:271-280 | no SHA/log; text only |
| F-0109 | NOT CONFIRMED | CL:272-275, CL:319 | text only |
| F-0234 | NOT CONFIRMED | TOKEN_OPTIMIZATION_CACHE_PREFIX_STABILIZATION.md:315,329 | text only |
| D-0598 | NOT CONFIRMED | not recorded | links/rows: fixture_strict_adapter_parity x4, F-04 family |
| D-0607 | NOT CONFIRMED | not recorded | links/rows: F-D2-07, F-D3-03, F-D3-07; F-D5-05 not searched |
| D-0618 | NOT CONFIRMED | not recorded | links/rows: launcher_05, Celery/Kafka/RabbitMQ identity mapping |
| D-0403 | NOT CONFIRMED | not recorded | run or test: recorded run of check_architecture_boundary_chaos.py |
| F-0098 | NOT CONFIRMED | not recorded | run or test: negative test for test_sxf_q21; gate does not read the checklist |
| F-0226 | NOT CONFIRMED | scripts/docs/check_docs_domain_pairs.py:116-124 | run or test: does not resolve the reliability plan name |
| F-0054 | NOT CONFIRMED | not recorded | run or test: at the freeze SHA (later) |
| F-0082 | NOT CONFIRMED | not recorded | run or test: at the freeze SHA (later) |
| D-0408 | NOT CONFIRMED | RM "FAIL retained" (line not given) | decision/audit: RM "FAIL retained" vs 27 passed |
| D-0514 | NOT CONFIRMED | not recorded | decision/audit: no audit report |
| D-0517 | NOT CONFIRMED | not recorded | decision/audit: no audit report |
| F-0164 | NOT CONFIRMED | not recorded | decision/audit: gate not in enterprise-audit FREEZE mode |
| F-0176 | NOT CONFIRMED | not recorded | decision/audit: DUP exception |
| F-0224 | NOT CONFIRMED | not recorded | decision/audit: owner split or waiver |

## CLOSABLE (5)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0067 | CLOSABLE | RM:571 + addendum ADD:25 | none recorded |
| D-0085 | CLOSABLE | intergrax/skills/execution_pinning_persistence.py:314,411; eder_triage/EDER_P9_GATE_RUNS.txt:54-56 | first update HISTORICAL_RESIDUAL_FINDINGS_REGISTER.md:14 ("TRACKED") |
| F-0123 | CLOSABLE | docs/project/architecture/AGENT_CONTRACTS_AND_ASSEMBLY.md:213-218; docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-09/W4_INDEPENDENT_VERDICTS_S3_09.md:124 | none recorded |
| F-0151 | CLOSABLE | intergrax/globals/settings.py:35-41; docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-20/COR_DRV_CLS_RECORD.md:67 | none recorded |
| F-0225 | CLOSABLE | AUTONOMOUS_WORK.md:40,45,986; W4_INDEPENDENT_VERDICTS_S3_09.md:187 | row is INGESTED: triage first |

## Fix confirmed, audit needed (36), sent to the audit waves

The R2 reader confirmed the fix; whether the row may close depends on the independent audit. The audit wave results are in the records P42-C (P36) and P42-D (P37).

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0011 | FC, audit needed (P32) | not recorded in the result | gap register ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:25 still says "B6 unsigned" |
| D-0070 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0074 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0084 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0077 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0081 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0189 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0206 | FC, audit needed (P32) | not recorded in the result | annotate RM:575, RM:652, RM:711 first |
| D-0210 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0211 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0212 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0217 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0237 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0240 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0376 | FC, audit needed (P32) | not recorded in the result | none recorded |
| D-0518 | FC, audit needed (P33) | not recorded in the result | check whether ECS-S5-19/V_AUD_INDEPENDENT_VERIFICATION.md:52 already is the audit |
| D-0523 | FC, audit needed (P33) | not recorded in the result | none recorded |
| D-0524 | FC, audit needed (P33) | not recorded in the result | RM:398 DP-09 asks for an artefact or audit |
| D-0528 | FC, audit needed (P33) | not recorded in the result | RM:398 DP-09 asks for an artefact or audit |
| D-0532 | FC, audit needed (P33) | not recorded in the result | RM:398 DP-09 asks for an artefact or audit |
| F-0009 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0010 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0021 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0030 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0032 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0044 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0047 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0048 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0057 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0085 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0089 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0095 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0100 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0130 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0139 | FC, audit needed (P34) | not recorded in the result | none recorded |
| F-0174 | FC, audit needed (P34) | not recorded in the result | none recorded |

## Fix confirmed, audit tbd, reader says audit not needed (63)

The source says these are closable only if triage may record "no" for the independent audit need. The audit-need decision is not made here.

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0174 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0180 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0184 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0188 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0216 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0222 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0233 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0236 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0248 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0257 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0259 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0280 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0322 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0390 | FC (P32) | not recorded in the result | closable only if triage may record "no" |
| D-0402 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0413 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0435 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0446 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0459 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0463 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0466 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0467 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0468 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0509 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0512 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0515 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0521 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0551 | FC (P33) | not recorded in the result | closable only if triage may record "no" |
| D-0597 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0599 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0600 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0601 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0602 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0603 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0604 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0605 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0606 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0608 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0609 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0610 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0611 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0612 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0613 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0614 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0615 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0616 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0617 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0619 | FC (P33) | not recorded in the result | closable only if triage may record "no"; closure condition wants linked rows for resulting work, linked_reg_ids empty |
| D-0620 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0621 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0622 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0623 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0624 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0625 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0626 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0627 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0628 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0629 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0630 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| D-0631 | FC (P34) | not recorded in the result | closable only if triage may record "no" |
| F-0037 | FC (P34) | not recorded in the result | closable only if triage may record "no"; needs the consistency check green |
| F-0051 | FC (P34) | not recorded in the result | closable only if triage may record "no"; needs the consistency check green |
| F-0061 | FC (P34) | not recorded in the result | closable only if triage may record "no" |

## Non-claims

- No row is closed or accepted by this record. "Closable" is the reader opinion, not a closure; closure needs the register fields (README section 5: closure evidence, closing SHA, reviewer).
- The source records the fix evidence only for the 5 closable rows; for the other classes the evidence is not recorded.
- The reader said "audit not needed" for 63 rows; that is not an audit decision of the register (`needs_independent_audit` stays as it is).
- No test or gate was run by the readers.

## Index of all audited rows (AFS-W2-03, P42)

Records: A = `EDER_INDEPENDENT_AUDIT_C1_C2_AFS_W2_03_P42.md`, B = this record, C = `EDER_INDEPENDENT_AUDIT_WAVE_A_AFS_W2_03_P42.md`, D = `EDER_INDEPENDENT_AUDIT_WAVE_B_AFS_W2_03_P42.md`, E = `EDER_NON_AUTHOR_READ_AFS_W2_03_P43.md`. Owner is the spec task that owns the row settlement: AFS-W2-03 unless the source names another task. Closure always also needs the register fields of README section 5 (closure evidence, closing SHA, reviewer, `independent_audit_ref` where `needs_independent_audit` is yes); nothing here closes a row.

| Rows | Record | Verdict | Still needed before the row can close | Owner |
|---|---|---|---|---|
| D-0024, D-0025, D-0026, D-0032, D-0033, D-0034, D-0263, D-0277, D-0278, D-0284, D-0288, D-0289, D-0292, D-0295, D-0300, D-0301, D-0320, D-0321, D-0323, D-0329, D-0360, D-0379, D-0386, D-0388, D-0391, D-0464, D-0465, D-0304, D-0330, D-0347, D-0351, D-0331, D-0369, D-0336, D-0345, D-0352, D-0370, D-0337, D-0353, D-0366, D-0404, D-0406, D-0461, D-0519 | A | C1 CONFIRMED | register edit citing the record; no further item recorded in the source | AFS-W2-03 |
| D-0516, D-0302, D-0472 | A | C1 CONFIRMED with condition | 0516: settle before survivor 0180 closes; 0302: read as the R7-Q rollup (RM:2212, RM:2213, RM:2230); 0472: correct the citation RM:2042 | AFS-W2-03 |
| D-0297, D-0342, D-0346, D-0349, D-0363, D-0365, D-0367, D-0394, D-0396, D-0456, D-0458, D-0469 | A | C1 REFUSED | 0297 0342 0346 0349 0363 0365 0367 0394 0396: name a survivor that carries the IMPL-01 obligation; 0456 0458: resolve the document mismatch (dossier PASS_SCOPED vs roadmap READY FOR AUDIT); 0469: second half not in 0194 | AFS-W2-03 |
| D-0306, D-0348, D-0425, D-0462, D-0547, D-0596 | A | C2 CONFIRMED | register edit citing the record (0348: cite RM:2201; 0596: add CR:60) | AFS-W2-03 |
| D-0018 | A | C2 REFUSED (substance) | closure condition not shown met | AFS-W2-03 |
| D-0195 | A | C2 REFUSED (substance) | "historical PASS only", AFS-W7-05 pending | AFS-W7-05 (named in the source) |
| D-0241 | A | C2 REFUSED (substance) | relies on pending AFS-W7-05 | AFS-W7-05 (named in the source) |
| D-0261 | A | C2 REFUSED (substance) | RM:2256 "EXACT_BLOCKERS ONLY" open | AFS-W2-03 |
| D-0267 | A | C2 REFUSED (substance) | RM:2254, RM:2255 FULL not run (0266 could carry it) | AFS-W2-03 |
| D-0356 | A | C2 REFUSED (substance) | RM:2225 FULL unrun (AFS-W7-02) | AFS-W7-02 (named in the source) |
| D-0511 | A | C2 REFUSED (substance) | CR:15 unexamined evidence gap | AFS-W2-03 |
| D-0543 | A | C2 REFUSED (substance) | CR:36 children not content-reviewed | AFS-W2-03 |
| D-0585 | A | C2 REFUSED (substance) | RM:586, CR:54 link not examined | AFS-W2-03 |
| D-0589 | A | C2 REFUSED (substance) | W4REC:162 missing audit reserved for the Operator | Operator (reserved, per the source) |
| D-0187, D-0196, D-0197, D-0198, D-0199, D-0200, D-0235, D-0242, D-0243, D-0244, D-0245, D-0247, D-0250, D-0251, D-0252, D-0258, D-0272, D-0276, D-0283, D-0411, D-0414, D-0415, D-0416, D-0417, D-0420, D-0421, D-0422, D-0424, D-0426, D-0433, D-0434, D-0438, D-0439, D-0451, D-0471, D-0182, D-0230, D-0291, D-0299, D-0305, D-0307, D-0308, D-0312, D-0313, D-0314, D-0315, D-0316, D-0317, D-0324, D-0333, D-0335, D-0338, D-0355, D-0357, D-0373, D-0377, D-0381, D-0382, D-0392, D-0400, D-0437, D-0580, D-0581, D-0586, D-0590 | A | C2 REFUSED (citation) | correct the citation to the line given in the record, then re-read (0451: better evidence; 0414: say the e2e verification is unrun and belongs to RM:583) | AFS-W2-03 |
| D-0067, D-0085, F-0123, F-0151, F-0225 | B | CLOSABLE | closure fields; D-0085 first update HISTORICAL_RESIDUAL_FINDINGS_REGISTER.md:14; F-0225 triage first | AFS-W2-03 |
| D-0174, D-0180, D-0184, D-0188, D-0216, D-0222, D-0233, D-0236, D-0248, D-0257, D-0259, D-0280, D-0322, D-0390, D-0402, D-0413, D-0435, D-0446, D-0459, D-0463, D-0466, D-0467, D-0468, D-0509, D-0512, D-0515, D-0521, D-0551, D-0597, D-0599, D-0600, D-0601, D-0602, D-0603, D-0604, D-0605, D-0606, D-0608, D-0609, D-0610, D-0611, D-0612, D-0613, D-0614, D-0615, D-0616, D-0617, D-0619, D-0620, D-0621, D-0622, D-0623, D-0624, D-0625, D-0626, D-0627, D-0628, D-0629, D-0630, D-0631, F-0037, F-0051, F-0061 | B | FC, audit tbd | triage decision whether the audit may be recorded as "no"; P33 D-0597..0619: linked rows for resulting work; F-0037, F-0051: consistency check green | AFS-W2-03 |
| D-0012, D-0102, D-0103, D-0106, D-0234, F-0011, F-0013, F-0014, F-0018, F-0027, F-0040, F-0041, F-0086, F-0109, F-0234, D-0598, D-0607, D-0618, D-0403, F-0098, F-0226, F-0054, F-0082, D-0408, D-0514, D-0517, F-0164, F-0176, F-0224 | B | NOT CONFIRMED | the missing item of the row in record B (text fix, link or row, run or test, decision or audit) | AFS-W2-03 |
| D-0070, D-0217 | C | INSUFFICIENT | committed green log or JUnit at an exact SHA (D-0070, plus the OD-HIST03-B ruling); head run of the ebh_7 gate and independent re-verification (D-0217) | AFS-W2-03 |
| D-0074, D-0077, D-0081, D-0084, D-0189, D-0206, D-0210, D-0211, D-0212, D-0237, D-0240, D-0376, D-0518, D-0523, F-0139 | C | PASS WITH LIMITS | the limits L1 (code drift since the run SHA), L2 (impact class and triage fields), L3 (raw log) and the row note of record C | AFS-W2-03 |
| D-0011, D-0524, D-0528, D-0532 | D | **FAIL** | D-0011: cite the signed B6 record and correct GAP:25; D-0524 and D-0528: independent exact-SHA audit and classification; D-0532: reconcile RM:396 with RM:472 and RM:2077, the existing audit covers one-shot SQLite resume only | AFS-W2-03 (D-0011 bound to PENDING_FREEZE_AUDIT) |
| F-0021 | D | PASS | register edit citing the record | AFS-W2-03 |
| F-0009, F-0010, F-0030, F-0032, F-0044, F-0047, F-0048, F-0057, F-0085, F-0089, F-0095, F-0100, F-0130, F-0174 | D | PASS WITH LIMITS | the limit of the row in record D (F-0048 and F-0047 are bound to PENDING_FREEZE_AUDIT / PDC close) | AFS-W2-03 |
| F-0015 | E | NOT MET | tracked, SHA-pinned accepted-limitation record; Operator act; audit need decision | AFS-W2-03 (Operator act) |
| F-0032, F-0048, F-0095 | E | MET | G6 audit, closing SHA, register fields | AFS-W2-03 |
| F-0089, F-0130 | E | NOT MET (before repair) | new non-author confirmation of the repaired texts, then G6 audit | AFS-W2-03 |

Rows read twice: F-0032, F-0048, F-0089, F-0095, F-0130 appear in D and E; each record keeps its own verdict.

## Citation check

Mechanical check at `85521d1e9` (audited SHA as given in the source): the path must exist and every cited line must be in range. Aliases RM, CR, CL, GAP, FRZM, ADD are resolved as stated in the record; a bare file name is resolved only when it is unique in the tree. Line numbers written without a path (":NN") and scratch-file names are not checked. 55 distinct path and line citations were checked.

Broken or unchecked citations (the verdicts above are not repaired):

- `AUTONOMOUS_WORK.md:40,45,986`: file name not unique at the audited SHA, not checked
