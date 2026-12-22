# AFS-W7-02 independent B6 audit at the ratified M3: verdict record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-02). This record stores the auditor's verdict and its evidence. It is not an acceptance.

## Status in two lines (kept separate)

- **Audit verdict: PASS** at M3 = `026479a835588a281517cf302e390e6770b725bc` (merge of #2274, tree `a3487483837c9bbbac4b5aabcacaf42b5dbca9ac`, ratified by the Operator 2026-12-21T18:07:33Z, OD-AF-46), judged at development `dc4d4faeca772520fb09c9c4550aa36491a34499`.
- **Auditor independence at this M3: ruled.** OD-AF-47 ruling 5 (2026-12-22, `docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`): an AI auditor may be the independent auditor of the B6 audit of the EBH-7 rerun at this M3. **B6 acceptance is not declared by this record**, and no machine-read field states it; the ruling answers only the independence question. The auditor did not dispatch the GitHub replay. Until 2026-12-22 this line read: B6 acceptance OPEN, awaiting the Operator's independence ruling for this M3 (R-W6-03-F03, OD-AF-14 point 3 and OD-AF-14A point 3 covered earlier pins only, 4ca3faaa and 26e8fa20). Update 2026-12-22 (OD-AF-48): that M3 is not final; this verdict and the replay are observed at 026479a8, to be repeated at the new M3. Ruling 5 was given for the M3 it names.

## Verdict and evidence

Verdict text (verbatim, one path scrubbed, see below): [`AFS_W7_02_B6_M3_evidence/B6_AUDIT_VERDICT.md`](./AFS_W7_02_B6_M3_evidence/B6_AUDIT_VERDICT.md). Evidence beside it in `AFS_W7_02_B6_M3_evidence/`; sha256 of each committed file in `SHA256SUMS.txt`. Auditor: independent AI auditor session (wrote none of the EBH-7 evidence; edited, committed and pushed no repository file). Local run: Windows 11, Python 3.12.11, uv 0.13.4, `uv sync --extra dev-ci --frozen`, one pytest process over the 58 arguments of `pytest_profile.command` (`pytest_profile_args.txt`). The GitHub replay (run 50872814980) ran on Linux.

Numbers checked against the committed JUnit by the recorder (parsed `junit.xml`): 766 testcases, 757 passed, 9 skipped, 0 failures, 0 errors, 766 distinct ids. Equal to `junit-summary.json` (`PASS tests=766 passed=757 failed=0 errors=0 skipped=9 xfailed=0`), `pytest.log` (`757 passed, 9 skipped, 1 warning in 544.64s`), `pytest.exit` 0, `f10-attestation.json` (PASS, 71 nodes, 0 problems), `skip-disposition.json` (PASS, 9 of 9 registered) and `compare_with_ci_junit.txt` (local and remote both 766 / 757 / 9; missing 0, extra 0, outcome differences 0).

Scrub: the local `junit.xml` (9 places) and `pytest.log` (warning and junit path lines) contained private absolute paths (drive, user project directory and worktree name). They were replaced by `<repo>/`. `B6_AUDIT_VERDICT.md` had one private proof-directory path, replaced by a pointer to the evidence directory. Line endings were normalised to LF (`pytest.log` had CRLF in some progress lines). No other change. No variable value, token or credential was present. Hashes of the originals before scrub and LF normalisation: `junit.xml` `c8378db04c5618915a78ebc72ac8a17c46839f2715d79ef80266ec853f048860`, `pytest.log` `f2500fc75c2b5b930fc0ec590f117d5bb6b7f62523a158f824a4b720976eb90f`, `B6_AUDIT_VERDICT.md` `1fee52add72a5e3e91fe10246e64fedb4b12f10b667c72a4ba083d14a2384cf0`; the committed hashes are in `SHA256SUMS.txt`. Re-encoding: `compare_with_ci_junit.txt` and `pytest.log` contained an em dash as the single cp1252 byte 0x97 (not valid UTF-8). Both were decoded as cp1252 and written as UTF-8 with LF, with no other content change. Digests before the re-encoding: `compare_with_ci_junit.txt` `1855c3084b2256ab2e6f5f3bbcfabd1fc36bd473ff5fb63d91d49aee5d30ff66` (equal to the original, which had no private path), `pytest.log` after scrub and LF normalisation `01922fa63cb943f0264cfebf913e7d38b4370197f1fa3df024cb875903ea860a` (original above). Committed digests now: `compare_with_ci_junit.txt` `77f8529d8d8ae6b16d5e16e2f32e67de2d06442af249ab5d8c55732596609d36`, `pytest.log` `21627e2544554258635d9ede71517f3761edbb9699dca6fbceffe6c8dc31c4ac` (also in `SHA256SUMS.txt`). The other files were copied unchanged.

## Auditor's notes that stay open (not closed by this verdict)

- KR-52..KR-56 stay **PENDING-ENV** (5 rows, 22 environment nodes); no PROVEN-ENV is claimed until the service workflow run of OD-AF-45 ruling 2.
- Six EDER rows and one partial marker are open (OD-AF-46).
- The FRZ-PLG-02 wording is open (OD-AF-46).
- EDER-D-0569 (independent re-execution of the EBH-7 replay suite) was performed by this audit; updating the debt row is for the ledger owner and is not done here.
- The audit ran on Windows against the Linux replay; outcomes and skip messages were identical.

## Lines listed for change once the Operator ruled on independence at this M3

Applied 2026-12-22 (items 1 to 5) after OD-AF-47 ruling 5. The list is kept as written at publication: If the Operator rules that the AI auditor satisfies independence at M3 `026479a8`, record that ruling first as an Operator decision file, then:

1. In this file, replace the line "B6 acceptance: OPEN, awaiting the Operator's independence ruling for this M3" with the ruling reference.
2. In `ebh_7_p03_independent_replay/L3_REPLAY_RECORD.md` (lines 10 and 23), `ebh_7_p03_independent_replay/B6_EVIDENCE_CONSISTENCY_MATRIX.md` (lines 12 and 37), `ebh_7_p03_independent_replay/EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md` (lines 3 and 55), `EBH_7_SHA_LADDER.md` (lines 40 and 70) and the `last_replay.note` and `TEST_EXECUTION_NOTE` of `ebh_7_p03_independent_replay/MANIFEST.json`: each carries the phrase "B6 acceptance OPEN pending the Operator's independence ruling" (or "is OPEN pending ..."); replace it with the ruling reference.
3. `ebh_7_p03_independent_replay/MANIFEST.json`: no field has acceptance meaning today and none was changed. `INDEPENDENT_ACCEPTANCE_BASELINE_SHA` (`dc18e36d9`) and `certification_banner` stay as they are unless the ruling states otherwise.
4. `arch_freeze_program/w6_audits/AFS_W6_11_M3_PIN_RECORD.md` (the "Update 2026-12-21" paragraph at line 3) and `arch_freeze_program/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md` (the "Update 2026-12-21" paragraph at the end): "B6 acceptance ... OPEN" becomes the ruling reference.
5. Regenerate `ebh_7_p03_independent_replay/ARTIFACT_DIGESTS.json` with `scripts/qualification/render_ebh7_p03_artifact_digests.py` after any of these edits, in a separate commit.
