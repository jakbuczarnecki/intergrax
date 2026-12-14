# EDER independent audit record: wave A, 17 rows (AFS-W2-03, record P42-C)

## Auditor and revision

- Auditor kind: independent read-only AI agent (sub-agent `a8785452225ebd3ae`, "P36 independent audit wave A" in the source), no tests run. It is not the author of the audited rows. Model identity and prompt are not recorded.
- Audited SHA as given in the source: `45b8f9699` (abbreviated). Test counts quoted below carry their own run SHA from the source.
- Source: scratch file `P36_AUDIT_A.md`. The 17 rows come from the R2 reading (P32, P33, P34); the other rows of that audit class are in the P42-D record.
- Limits defined by the source: L1 = code drift since the run SHA not checked (needs `git diff <run SHA>..head` on the covered files); L2 = freeze impact class still UNKNOWN, condition "triage record sets owner_ref, severity, impact class, next_track"; L3 = raw log not committed.

## Counts

0 FAIL, 15 PASS WITH LIMITS, 2 INSUFFICIENT (total 17).

## INSUFFICIENT (2)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0070 | INSUFFICIENT | not recorded | no committed green log or JUnit at the exact SHA for `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`; the OD-HIST03-B ruling for PRD/SEC/REL rows is only routed (`docs/project/maintainers/qualification/historical_certification_campaign/decisions/OPERATOR_DECISION_RECORDS_W0.md:122-140`) |
| D-0217 | INSUFFICIENT | not recorded | "QUALIFIED" is derived from static concern lists; needs a head run of `tests/qualification/ebh_7/test_ebh_7_audit_remediation_gates.py` and independent re-verification T-B7-VBN-INDEPENDENT-ACCEPT; L2 |

## PASS WITH LIMITS (15)

| Row | Verdict | Evidence path:line | Condition or limit |
|---|---|---|---|
| D-0074 | PASS WITH LIMITS | 9 passed @2756394d3 | L1, L3 |
| D-0077 | PASS WITH LIMITS | invoker.py:2169-2174,2235-2240; docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_REMAINING_EXACT_BLOCKERS.md:23 | still QUEUED; L1, L3 |
| D-0081 | PASS WITH LIMITS | docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_REMAINING_EXACT_BLOCKERS.md:27 | still Q-11 TO_SCHEDULE; L1 |
| D-0084 | PASS WITH LIMITS | applications/cli/doctor_diff_app.py:25; applications/cli/doctor_health_app.py:25 | importlib of shipped_product_manifest_catalog is not seen by the gate, no sanction found; L1 |
| D-0189 | PASS WITH LIMITS | 368 passed @52405886b | L1, L2, L3 |
| D-0206 | PASS WITH LIMITS | RM:575, RM:652, RM:711 | stale allowlist entries; roadmap "FAIL retained"; L1, L2 |
| D-0210 | PASS WITH LIMITS | 20 passed @8151506f6 | L1, L2 |
| D-0211 | PASS WITH LIMITS | 20 passed @8151506f6 (shared with D-0210, D-0212) | L1, L2 |
| D-0212 | PASS WITH LIMITS | 20 passed @8151506f6 (shared with D-0210, D-0211) | L1, L2 |
| D-0237 | PASS WITH LIMITS | 693 passed @de401dfbf | no type-check record for nexus_loop.py; L1, L2, L3 |
| D-0240 | PASS WITH LIMITS | 127 passed @c3ee10e61; RM:445; CL:265 | roadmap and checklist disagree on independent acceptance; L1, L2, L3 |
| D-0376 | PASS WITH LIMITS | not recorded | L1, L2 |
| D-0518 | PASS WITH LIMITS | 92 passed @8151506f6 | companion test_g01_ebh3_scan_roots.py; L1, L2 |
| D-0523 | PASS WITH LIMITS | test_ebh_4_r1_nexus_encapsulation_gate.py:36 | skip names match absolute path parts, so a checkout under .tmp/build/tests scans nothing; "from intergrax.runtime import nexus" is not detected; L1, L2 |
| F-0139 | PASS WITH LIMITS | docs/project/architecture/MEMORY_ARCHITECTURE.md:535; memory_provider_admission.py:741 | doc says a session plugin needs no trusted evidence, code requires it; L1 |

The source does not tie the L1 to L3 labels beyond the entries shown; where the source lists the labels they are reproduced exactly (D-0189 "L1-3", D-0237 "L1-3", D-0240 "L1-3" are shown as L1, L2, L3).

## Non-claims

- PASS WITH LIMITS is not PASS and closes nothing. D-0070 and D-0217 are not supported by evidence the auditor could accept.
- No row is closed, accepted or re-rated; register.jsonl is unchanged. The limits L1 to L3 stay open for every row that carries them.
- The auditor ran no test; the pass counts above are runs quoted from existing logs at the SHAs given, not runs of this audit.

## Citation check

Mechanical check at `45b8f9699` (audited SHA as given in the source): the path must exist and every cited line must be in range. Aliases RM, CR, CL, GAP, FRZM, ADD are resolved as stated in the record; a bare file name is resolved only when it is unique in the tree. Line numbers written without a path (":NN") and scratch-file names are not checked. 14 distinct path and line citations were checked.

No broken citation found.
