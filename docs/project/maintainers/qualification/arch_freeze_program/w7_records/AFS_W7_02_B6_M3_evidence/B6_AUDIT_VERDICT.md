# B6 independent audit verdict, AFS-W7-02, M3 = 026479a835588a281517cf302e390e6770b725bc

VERDICT: PASS

Role: independent auditor (wrote none of the EBH-7 evidence; no repository file edited, committed or pushed).
Worktree branch `afs-w7-02-b6-audit` (own worktree). Test HEAD: e6708ab76cd7cd71d47fb34a72f8e20d3a13cb48 (development at start).
Judgement HEAD (after re-fetch; record PR #2277 merged 2026-12-21T19:05:44Z): dc4d4faeca772520fb09c9c4550aa36491a34499 (origin/development).
Proof files: copied beside this file, `AFS_W7_02_B6_M3_evidence/` (original working directory not committed; environment.txt, full/junit.xml, full/pytest.log, verify*-*.txt/log, compare.txt, f10-attestation.*, junit-summary.*, skip-disposition.*, gh-run.json, gh-artifacts.json, f10_rows.json, c4_paths.txt).

## 1. Environment
- `git fetch origin development`; `git switch -C afs-w7-02-b6-audit FETCH_HEAD`; HEAD e6708ab76c. `uv sync --extra dev-ci --frozen` exit 0.
- Windows 11 (10.0.26300), Python 3.12.11, uv 0.13.4, uv.lock sha256 9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541 (unchanged M3..HEAD).
- The CI job runs on Linux; this run is Windows. No outcome differed (section 2).

## 2. Local re-execution of the MANIFEST pytest_profile
- Command: the 58 `tests/...` arguments of `pytest_profile.command` (extracted mechanically from MANIFEST.json, args.txt), flags `-q --tb=line`, plus `--junitxml` and `--basetemp` under the proof dir. No hook refused it: ONE process, no split needed; union = manifest list (58 of 58 by count).
- Exit code 0. `757 passed, 9 skipped, 1 warning in 544.64s (0:09:04)`. JUnit: 766 tests, 0 failures, 0 errors, 0 duplicate testcase ids.
- A first attempt (background job ended with its launcher shell, empty log, no JUnit) was discarded; the result above is the second, complete run. No unlock variable set, no foreign process killed.
- Comparison with the CI JUnit of run 50872814980 (766 tests / 9 skipped; comparison only, not used as my result): missing ids 0, extra ids 0, outcome differences 0, skip messages identical for all 9. Local reds: 0; extra skips: 0 (compare.txt).
- `attest_ebh7_f10_execution.py` on the local JUnit (M3, replay head HEAD): exit 0, `f10_attestation=PASS nodes=71 problems=0`.
- `ebh7_junit_evidence.py summary`: exit 0, `PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`.
- `ebh7_junit_evidence.py skip-disposition`: exit 0, `PASS skipped=9 registered=9 problems=0`.
- 9 skips opened against EBH_7_SKIP_DISPOSITION_REGISTER.md rows 1-9: same 9 node ids, all ACCEPTED_NA; reasons match the skip messages ("proof requires tmp_path", "async/governed_execution proofs run in tenant_platform_e2e module", gitignored local proof staging .tmp/ absent in a clean checkout).

## 3. verify_ebh7_p03_immutable_evidence.py (test = evidence = M3)
- At e6708ab76c and again at dc4d4faeca (replay head = HEAD): git-objects exit 0 PASS; identity exit 0 PASS; replay-disk exit 0 PASS. At dc4d4faeca also manifest-pins exit 0 PASS and git-clean exit 0 PASS.
- Executable identity by own diff: `git diff --name-only M3 e6708ab76c` = 15 files, all under docs/project/maintainers or governance. `git diff --quiet M3 HEAD -- tests scripts intergrax agents applications pyproject.toml uv.lock .github` exit 0 at e6708ab76c and at dc4d4faeca.
- gh reads: run 50872814980 = Regression gate, workflow_dispatch, status completed, conclusion success, headSha 4b1d8d912ffdc69bf80f1b7966f51dd38ced9d3b (re-pin #2276). Artifact `ebh7-p03-l3-026479a835588a281517cf302e390e6770b725bc`, digest `sha256:4db7c408464169bfdb71120a61383c3e6b2e57876368dec3eb1b9f686b617715` (equals the required value), not expired.

## 4. F10 matrix C1-C5 (own checks, matrix at M3)
- Own parser: C1 32 rows (30 PASS, 2 N/A_WITH_EVIDENCE), C2 43 PASS, C3 105 (99 PASS, 6 N/A_WITH_EVIDENCE), C4 11 PASS, C5 3 PASS; 0 FAIL; equals the header table.
- Every untruncated evidence test path exists and lies under a MANIFEST profile argument (0 missing, 0 outside). Cells display-truncated with an ellipsis were skipped by my parser; the F10 gate (`test_b6_f10_matrix_markdown_matches_generated`, normative certification) ran green inside the 766 tests.
- C4: accepted 5a3a05347aae is an ancestor of authorized 81679e67225f, which is an ancestor of M3 (exit 0, exit 0). `git diff --name-only 5a3a05347aae M3` = 10808 paths = the matrix count. Class counts sum to 10973 because classify_change is multi-class with longest-prefix rule (tests/qualification/ebh_7/_ebh7_f10_ecap_normative_matrix.py:654-668). Sample: 77 intergrax/contracts paths <= contract 90; 137 intergrax/integrations <= vendor-backend 180.
- C2 owners opened: DUPX-CAND-01/-12/-13, DUPX-GAP-L3-TIER3-DEDUPE, DUPX-F-COMPAT-R3-FENCE (DUP_X_FINDINGS_REGISTER.md:27); owner paths docs/project/architecture/TOOLS.md and intergrax/tools/registry/ exist.
- C3 concerns opened: integration.relational_store, persistence.relational_sqlite_lab, integration.document_store, llm.embedding found in tests/qualification/ebh_5; slug_for_category and resolve_from_profile exist under intergrax/applications/_shared.
- C5: three rows PASS, executed in-process by the F10 gate node (green).

## 5. Conditions of AFS_W6_11_B6_AUDIT_VERDICT_M3PRIME re-judged at M3
1. Product tree = G2 a07699795568a1778e1e7a49528eaccc4d3ee721: MET. G2 is an ancestor of M3 (exit 0); `git diff --quiet G2 M3 -- intergrax agents applications scripts .github pyproject.toml uv.lock` exit 0; same G2..e6708ab76c and G2..dc4d4faeca (exit 0).
2. Replay recorded: MET. After re-fetch PR #2277 (merge commit dc4d4faeca) is on origin/development. MANIFEST last_replay: PASS, run 50872814980, 766 tests / 757 passed / 9 skipped / 0 failed, test = evidence = M3, replay head 4b1d8d91; L3_REPLAY_RECORD.md line 23 records PASS. Values equal my gh reads and the JUnit.
3. No open FIX row: MET. known_red_register.v1.json: 57 rows; all 38 FIX-disposition rows are red_class FIXED; PROVEN-ENV 8; OUT 6; PENDING-ENV 5 (KR-52..56). No FIX-OPEN, UNKNOWN or EXPECTED-RED row.
4. Operator decision for this M3: MET. OD-AF-46-W7-FCS-M3-RATIFICATION-2026-12-21 records the verbatim answer "Ratyfikuję FCS = M3" at 2026-12-21T18:07:33Z for M3 026479a8 (merge of #2274, parents dc69d28b and eddc4616, tree a3487483837c9bbbac4b5aabcacaf42b5dbca9ac; my `rev-parse M3^{tree}` equals it). R a2967d93 and P1 69170de0 are ancestors of M3. Scope: FCS only, not ENTRY or CLOSED.

## Findings
- FAIL findings: none.
- Notes:
  1. CI ran on Linux, the audit on Windows; identical outcomes and skip messages.
  2. The known-red register now holds 5 PENDING-ENV rows (KR-52..56, 22 environment nodes) that the M3' verdict did not have. They are explicit in OD-AF-45/46, are not FIX rows, and stay unproven until the service workflow run of OD-AF-45 ruling 2; this verdict claims no PROVEN-ENV for them. OD-AF-46 also lists 6 open EDER rows, one partial marker and the FRZ-PLG-02 wording as open; they are outside the scope of this L3 replay audit and are not closed by it.
  3. Some F10 evidence cells are display-truncated in the markdown; the full node lists are verified by the F10 gate test, not by my parser.
  4. EDER-D-0569 asked for the independent re-execution of the EBH-7 replay suite; it is done here. Updating the debt row is for the ledger owner.

B6 VERDICT: PASS at M3 026479a835588a281517cf302e390e6770b725bc (judged at development dc4d4faeca772520fb09c9c4550aa36491a34499).
