# B6 independent audit verdict, AFS-W6-11 (run AFS-W6-11-P65), M3 candidate = 9d91c8120c83b6de36e1d7f164f78e351ee97002

VERDICT: PASS (technical verdict only)

Role: independent auditor session (wrote none of the EBH-7 evidence or records judged; no repository file edited, committed or pushed; no PR, no workflow dispatch, no unlock variable set). Whether an AI auditor session satisfies independence (specification Q2) for the B6 audit at THIS M3 candidate is an Operator matter and is NOT decided: the earlier rulings were each given for an earlier M3 and none names `9d91c812`; a ruling for this candidate has been asked of the Operator and is pending. This verdict claims no ruling. It does not accept B6, pin M3, or declare ENTRY or CLOSED.

Worktree branch `afs-w6-11-b6-audit-g6-run2` (own worktree). Test HEAD: b66a4797bb1c0179bdaa9f6b177a0b784b0167e4 (development at start).
Judgement HEAD (after re-fetch; record PR #2308 merged 2026-12-24T09:40:46Z): b66a4797bb1c0179bdaa9f6b177a0b784b0167e4 (origin/development).
M3 candidate F: merge commit of PR #2306, tree b1a2f70551ae470cf2bfe45be1bf1acf88d32832 (own `rev-parse`). Not pinned.
Proof files are beside this file; `SHA256SUMS.txt` covers them (pytest basetemp excluded).

## 1. Environment
- `git fetch origin development`; `git switch -C afs-w6-11-b6-audit-g6-run2 FETCH_HEAD`. `uv sync --extra dev-ci --frozen` exit 0.
- Windows 11 (10.0.26300), Python 3.12.11, uv 0.13.4, uv.lock sha256 9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541 (unchanged F..HEAD).
- The CI job runs on Linux; this run is Windows. No outcome differed (section 2).

## 2. Local re-execution of the MANIFEST pytest_profile
- Command: the 58 `tests/...` arguments of `pytest_profile.command`, extracted mechanically from MANIFEST.json (`pytest_profile_args.txt`, 58 unique of 58), flags `-q --tb=line`, plus `--junitxml` and `--basetemp` under the proof directory. No hook refused it: ONE process, no xdist. The harness moved it to the background after 180 s; it was not restarted, and this one run is the result.
- Exit code 0. `757 passed, 9 skipped, 1 warning in 629.30s (0:10:29)`. JUnit: 766 testcases, 0 failures, 0 errors, 0 duplicate ids.
- Comparison with the CI JUnit of run 51553970662 (comparison only, not my result): 766 vs 766, missing 0, extra 0, outcome differences 0, skip message differences 0 (`compare_with_ci_junit.txt`).
- `attest_ebh7_f10_execution.py` on the local JUnit (TEST = F, replay head = HEAD): exit 0, `f10_attestation=PASS nodes=71 problems=0`.
- `ebh7_junit_evidence.py summary`: exit 0, `PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`.
- `ebh7_junit_evidence.py skip-disposition`: exit 0, `PASS skipped=9 registered=9 problems=0`.
- 9 skips opened against `EBH_7_SKIP_DISPOSITION_REGISTER.md` rows 1-9: the same 9 node ids (0 unregistered, 0 stale), all ACCEPTED_NA; skip messages agree with each row's SKIP_REASON; every evidence node the register names is present and passed in my JUnit.

## 3. verify_ebh7_p03_immutable_evidence.py (TEST = EVIDENCE = F, replay head = HEAD b66a4797bb)
- git-objects, identity, replay-disk, manifest-pins, git-clean: each exit 0, `RESULT=PASS` (`verify-*.txt`).
- Executable identity by own diff: `git diff --quiet F HEAD -- tests scripts intergrax agents applications pyproject.toml uv.lock .github` exit 0; `git diff --name-only F HEAD` = 9 files, all under docs/project/maintainers/qualification. The same diff F..280bb9eb19 (replay head) exit 0.
- gh reads: run 51553970662 = Regression gate, workflow_dispatch, status completed, conclusion success, headSha 280bb9eb19af1df634258d7ad1ae82231a984025 (re-pin #2307); job `ebh7-p03-l3-qualification` success. Its log shows TEST_EXECUTION_SHA = EVIDENCE_PUBLICATION_SHA = F. Artifact `ebh7-p03-l3-9d91c8120c83b6de36e1d7f164f78e351ee97002`, digest `sha256:22afb7b62a784627ea5b4b51e85f4f70ed9c6f651b52b19cc85d21b7e28e0dfc` (equals the sha256 of my download and the replay record), not expired.

## 4. F10 matrix C1-C5 (own checks, matrix at HEAD, pinned to TEST = F)
- Own row count: C1 32 (30 PASS, 2 N/A_WITH_EVIDENCE), C2 43 PASS, C3 105 (99 PASS, 6 N/A_WITH_EVIDENCE), C4 11 PASS, C5 3 PASS; 0 FAIL; equals the header table (`f10_check.txt`).
- 33 untruncated evidence test paths: 0 missing, 0 outside the MANIFEST profile arguments. Display-truncated cells (53 ellipsis marks) were not parsed; the F10 gate nodes `test_b6_f10_matrix_markdown_matches_generated` and `test_b6_f10_normative_certification_computed` passed in my run.
- C4: accepted 5a3a05347aae is an ancestor of authorized 81679e67225f, which is an ancestor of F (exit 0, exit 0). `git diff --name-only 5a3a05347aae F` = 11200 paths = the matrix count. Class counts sum to 11368 because classify_change is multi-class with a longest-prefix rule. Sample: 77 intergrax/contracts paths <= contract 91; 142 intergrax/integrations paths <= vendor-backend 185.
- The candidate commit itself (#2306) adds 10 exact-path C4 rules in `tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py`; I read them, and confirmed that intergrax/ has no import of platform_proofs and that the wheel packages `intergrax` only.
- C2 owners opened (sample): DUPX-CAND-01/-12/-13, DUPX-GAP-L3-TIER3-DEDUPE, DUPX-F-COMPAT-R3-FENCE in DUP_X_FINDINGS_REGISTER.md; docs/project/architecture/TOOLS.md and intergrax/tools/registry/ exist.
- C3 concerns opened (sample): integration.relational_store, persistence.relational_sqlite_lab, integration.document_store, llm.embedding found in tests/qualification/ebh_5; slug_for_category and resolve_from_profile are in use under intergrax/applications/_shared.
- C5: three rows PASS, inside the F10 gate (green).

## 5. Conditions
1. Product tree = G2 ac333eac83a428f0db1f986fe63234cfb826320f: MET. G2 is an ancestor of F (exit 0); `git diff --quiet G2 F -- intergrax agents applications scripts .github pyproject.toml uv.lock` exit 0; the same G2..HEAD exit 0.
2. Replay recorded on development: MET. PR #2308 (head 35ee34d8cd) is merged as b66a4797bb, on origin/development after re-fetch. MANIFEST `last_replay` and `L3_REPLAY_RECORD.md` name run 51553970662, 766 tests / 757 passed / 9 skipped / 0 failed / 0 errors, TEST = EVIDENCE = F, replay head 280bb9eb19. Values equal my gh reads, the CI JUnit and my own JUnit.
3. Known-red register: MET. 57 rows; red_class FIXED 38, PROVEN-ENV 8, OUT 6, PENDING-ENV 5. All 38 FIX-disposition rows are FIXED. No UNKNOWN and no EXPECTED-RED row.
4. Pin authority (statement of fact, no MET/NOT MET): under specification section 1.8a rule 3 (OD-AF-51) the delegate may pin M3 only after an independent B6 PASS and the section 1.8 checkpoint at the M3 SHA. G2 ac333eac83 is recorded as pinned by the delegate under OD-AF-51 (OD-AF-50 record), not ratified by the Operator. The M3 pin is pending this verdict and that checkpoint; its absence is not a defect.

## Findings
- FAIL findings: none.
- Notes:
  1. CI ran on Linux, the audit on Windows; identical outcomes and skip messages.
  2. The known-red register holds 5 PENDING-ENV rows (KR-52..56) and 6 OUT rows. This verdict claims no PROVEN-ENV for the pending rows and does not judge the OUT rows.
  3. Some F10 evidence cells are display-truncated in the markdown; the full node lists are verified by the F10 gate tests, not by my parser.
  4. This audit does not run or claim the section 1.8 checkpoint (governance test set and full quality gate) at F.
  5. The C2, C3 and C4 class checks above are samples, not a row-by-row re-derivation.

B6 VERDICT: PASS at M3 candidate 9d91c8120c83b6de36e1d7f164f78e351ee97002 (judged at development b66a4797bb1c0179bdaa9f6b177a0b784b0167e4)
