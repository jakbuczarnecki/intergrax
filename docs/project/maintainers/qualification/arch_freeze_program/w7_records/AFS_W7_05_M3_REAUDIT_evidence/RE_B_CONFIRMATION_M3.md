# AFS-W7-05 re-audit b: confirmation of 8 rows at M3 026479a835588a281517cf302e390e6770b725bc
Development 0fd6499582. Read-only.

Files read: w7_records/AFS_W7_05_M3_REAUDIT_RECORD.md (sec 1, 3, row table); AFS_W7_05_M3_REAUDIT_evidence/ten10_runs.txt, t_ten10_detector.xml, t_ten10_mcp.xml (cases checked by name); AFS_W7_D1_CTL_OWNER_AND_TEN_TIEINS.md sec 2; AFS_W7_D1_HARNESS_FINAL_RECORDS.md (row O l.133); checklist HRN-02 l.291; .tmp/proof/w7-05/inv27/README.md.

| Row | Verdict | Reason |
|---|---|---|
| FRZ-TEN-10 | PASS | NT-TEN-10-1 ok (g_apps); NT-TEN-10-2 test_ten_07d_assertion_branch_refused_when_fails_closed ok in t_ten10_mcp.xml (5 ok, exit 0); NT-TEN-10-3 detector file 4 ok, exit 0, no skip. Clean checkout at M3. |
| FRZ-CTL-06 | PASS | CX replay 79 passed; only open dependency was TEN-10, now run; TEN-11/12 PASS at M3 (mcp_server_x 109+74, tenant_x 222). Tie-in sec 2 updated (superseded as history). |
| FRZ-CTL-07 | PASS | same |
| FRZ-CTL-09 | PASS | same |
| FRZ-CTL-11 | PASS | same |
| FRZ-CTL-12 | PASS | same, plus g_agents 4 UAEP posture cases ok |
| FRZ-HRN-01 | GAP (O) | The INV-27 limit stays an Operator question. The probes (nexus 13, gate 17, recovery 5 passed) are scratch files under .tmp, not test nodes in tests/, not gated, not in any catalog; they show no defect but do not create a node. They cover the three paths only in laboratory posture, and the README lists unprobed surfaces (adaptive promotion approval, stage-approval bridge, wake-up eligibility, debug HITL resume, declarative HITL grants, exposure/release approval) and an observation (caller-supplied APPROVE verdict skipped the paused step). Exact question: "Does the Operator accept the INV-27 residual (no committed test node for the three absence paths) for the freeze, on the strength of the probe evidence, as OD-AF-42 ruling 9 did for INV-30, or must the probes be committed as gated tests?" Recommendation: accept, or commit the probes (T, but a new test file only). P also remains: EX-D1-05/06 and INV-15 register corrections. |
| FRZ-HRN-02 | GAP (O) | D-IN edits are done (records 5.1 rows D, J, Q, X, Y cite nodes; W outside scope; l.291 updated). Remaining: row O of the A-Z scorecard is the same INV-27 residual, so it cannot be PASS before the HRN-01 decision. Closes with it. |

VERDICT: 6 PASS, 2 GAP
