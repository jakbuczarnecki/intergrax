# AFS-W6-11 independent B6 audit at M3

- Auditor: independent read-only reviewer sub-agent (tools Read, Grep, Glob only; no shell), not a producer of the evidence; orchestrator session 2507f248-c217-445f-bb9b-cff9fc52ab09, 2026-12-18.
- Subject: M3 = 26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0; G2 = bcb445293091656b47c22d6589b23398c0c23666.
- Evidence read: full log of GHA run 50301552995 (profile ebh7_p3_l3, replay head e3d934be70669dfabcdd59e0f67120f329d92a98), MANIFEST.json, EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md, AFS_W6_11_M3_PIN_RECORD.md, closure audit matrix, blocker register, known-red register.

## Findings

(1) Replay at M3: TEST_EXECUTION_SHA = EVIDENCE_PUBLICATION_SHA = 26e8fa20; replay head e3d934be (#2191, MANIFEST-only). manifest_pins PASS; 14 immutable git object / working tree digests PASS; git_status_clean PASS; executable_tree_identity PASS (M3..replay head: 10 paths, all qualification-docs allowlisted); f10_attestation PASS nodes=71 problems=0; pytest 757 passed, 9 skipped; strict JUnit tests=766 failed=0 errors=0 skipped=9 xfailed=0; skip_disposition PASS skipped=9 registered=9 problems=0; fail-closed exit step passed, no `##[error]` in the log.

(2) F10 matrix: "B6-F10 NORMATIVELY QUALIFIED / READY FOR INDEPENDENT B6 ACCEPTANCE", bound to 26e8fa20. C1 32 = 30 PASS + 2 N/A; C2 43/43; C3 105 = 99 PASS + 6 N/A; C4 11/11; C5 3/3; FAIL 0. The freshness and normative-ready tests in tests/qualification/ebh_7/ ran in the profile with no failure.

(3) Product tree = G2: asserted in the pin record; not checked by the CI run (which compares M3 with the replay head).

(4) B6 criteria: closure audit matrix OPEN_FINDING 0; blocker register 0 open RPL; known-red 46 rows = 37 FIXED + 8 PROVEN-ENV + 1 OUT; EXPECTED-RED-UNTIL only in the legend.

Findings: Medium - product tree = G2 only asserted. Low - records still PENDING for this run. Low - "no FIX row" read as "no open FIX row" needs explicit acceptance in AFS-W6-12. Info - main checkout MANIFEST lags development.

B6 VERDICT: PASS WITH CONDITIONS 26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0: (a) attach a mechanical G2 = M3 product-tree check over intergrax agents applications scripts .github pyproject.toml uv.lock; (b) record run 50301552995 in MANIFEST last_replay, L3_REPLAY_RECORD.md, B6_EVIDENCE_CONSISTENCY_MATRIX.md and pin record sections 5 and 6; (c) AFS-W6-12 explicitly accepts "no FIX row" as "no open FIX row".

## Condition status (orchestrator)

- (a) MET: `git diff --quiet G2 M3 -- <7 paths>` exit=0; all 7 path object ids identical (pin record section 2).
- (b) MET by PR #2192.
- (c) OPEN: Operator acceptance in AFS-W6-12.
