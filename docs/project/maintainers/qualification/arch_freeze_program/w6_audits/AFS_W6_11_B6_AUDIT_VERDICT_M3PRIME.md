# AFS-W6-11 independent B6 audit at M3'

- Auditor: independent read-only reviewer sub-agent (tools Read, Grep, Glob only; no shell), not a producer of the evidence; 2026-12-18. Text saved verbatim by the orchestrator (the auditor has no write tool).
- Subject: M3' = 4ca3faaa6c935424ecfb4ac027ae6222317cb412 (replaces M3 26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0 after PR #2198, I-8, returned to W6 per I-2); G2 = bcb445293091656b47c22d6589b23398c0c23666.
- Evidence read: full log of GHA run 50340215596 (profile ebh7_p3_l3, replay head 151951fdf63656ed4284ad35933b50484560b327 = #2199), tree_identity.txt, prior verdict (.tmp/proof/w6-11-b6/B6_AUDIT_VERDICT.md), and at 151951fd: MANIFEST.json, EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md, EBH_7_CLOSURE_EVIDENCE_AUDIT_MATRIX.md, EBH_7_B6_BLOCKER_REGISTER.md, arch_freeze_program/KNOWN_RED_REGISTER.md, OD-AF-14-M3-2026-12-18.md, AFS_W6_11_M3_PIN_RECORD.md.

## Findings

(1) Replay at M3': TEST_EXECUTION_SHA = EVIDENCE_PUBLICATION_SHA = 4ca3faaa (log l.54-55). Replay head 151951fd (#2199). immutable_git_objects PASS and immutable_working_tree PASS (14 digests each). manifest_pins PASS. git_status_clean PASS. executable_tree_identity PASS (M3'..replay head diff_paths_count=9, all on the qualification-docs allowlist). Pytest 757 passed, 9 skipped. f10_attestation PASS nodes=71 problems=0. junit_summary PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0. skip_disposition PASS skipped=9 registered=9 problems=0. No `##[error]`.

(2) F10 matrix bound to 4ca3faaa: "B6-F10 NORMATIVELY QUALIFIED / READY FOR INDEPENDENT B6 ACCEPTANCE". C1 32 = 30 PASS + 2 N/A; C2 43/43; C3 105 = 99 PASS + 6 N/A; C4 11/11; C5 3/3; FAIL 0.

(3) Product tree = G2, mechanically: `git diff --stat G2 M3' -- intergrax agents applications scripts .github pyproject.toml uv.lock` printed nothing; fail-closed form `git diff --quiet` exit 0 (tree_identity_quiet.txt, added by the orchestrator after the Low finding below). M3 -> M3' executable diff: 3 files under tests/ only. G2 ancestor of M3': exit 0.

(4) B6 criteria: closure audit matrix OPEN_FINDING 0; blocker register 0 open RPL; known-red 46 rows = FIXED 37, PROVEN-ENV 8, OUT 1; no FIX-OPEN, PENDING-ENV, UNKNOWN or EXPECTED-RED-UNTIL rows.

## Findings list (most severe first)

- Medium | operator_decisions/OD-AF-14-M3-2026-12-18.md:17,39 | OD-AF-14 points 1 and 3 bind M3 = 26e8fa20 and the B6 audit "at M3"; neither covers M3' = 4ca3faaa.
- Low | ebh_7_p03_independent_replay/MANIFEST.json:24 | last_replay still PENDING; run 50340215596 not recorded under docs.
- Low | w6_audits/AFS_W6_11_M3_PIN_RECORD.md:3 | pin record still describes M3 = 26e8fa20.
- Low | tree_identity.txt | `git diff --stat` exits 0 even with differences; use `git diff --quiet` (now attached as tree_identity_quiet.txt, exit 0).
- Info | KNOWN_RED_REGISTER.md section 3 point 6 | the I-8 governance-fast red was repaired by #2198 before M3'; correctly no KR row.

## Prior conditions

- (a) Mechanical G2 = M3 product-tree check: MET for M3'.
- (b) Record the replay run: MET for M3 (#2192); not yet met for M3' and run 50340215596.
- (c) "No FIX row" read as "no open FIX row": MET by OD-AF-14 point 2 (SHA-independent).

B6 VERDICT: PASS WITH CONDITIONS 4ca3faaa6c935424ecfb4ac027ae6222317cb412: (b') record run 50340215596 (replay head 151951fd) in MANIFEST last_replay, L3_REPLAY_RECORD.md, B6_EVIDENCE_CONSISTENCY_MATRIX.md and the pin record re-bound to M3'; (d) an Operator decision superseding OD-AF-14 point 1 for M3' = 4ca3faaa and extending point 3 (R-W6-03-F03) to this audit at M3' (reserved, AFS-W6-12); (a) and (c) met.
