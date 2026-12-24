# AFS-W6-11 independent B6 audit at the M3 candidate 9d91c8120c: verdict record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-11). This record stores the auditor's verdict and its evidence. It is not an acceptance.

## Verdict

- **Audit verdict: PASS** at M3 candidate `9d91c8120c83b6de36e1d7f164f78e351ee97002` (merge of #2306, tree `b1a2f70551ae470cf2bfe45be1bf1acf88d32832`), judged at development `b66a4797bb1c0179bdaa9f6b177a0b784b0167e4` (replay record PR #2308). The candidate is not pinned; M3 pin pending under OD-AF-51, section 1.8a rule 3.
- **B6 acceptance is not declared by this record.**
- Status: independent B6 audit verdict PASS (AI auditor; independence ruled by the Operator for this candidate on 2026-12-24, quoted in 'AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md'; formal decision file pending); M3 pin pending under OD-AF-51.

## Independence

Independence. The auditor is an AI auditor session that produced none of the audited EBH-7 evidence and none of the audited records (specification Q2). When the audit ran, no Operator ruling named this M3 candidate, and the auditor's verdict text says so. Operator ruling for this candidate, given in chat on 2026-12-24T10:13:46.507Z, verbatim: "Zatwierdzam opcję A" (English: "I approve option A"), in answer to the orchestrator's question, verbatim: "Czy zatwierdzasz opcję A: audytor AI jako niezależny audytor B6 dla kandydata M3 `9d91c8120c83b6de36e1d7f164f78e351ee97002`?" (English: "Do you approve option A: an AI auditor as the independent B6 auditor for the M3 candidate `9d91c8120c83b6de36e1d7f164f78e351ee97002`?"). Option A as put to the Operator: an AI auditor may be the independent B6 auditor for `9d91c812`, as ruled for the earlier M3 pins (OD-AF-14 point 3, OD-AF-14A point 3, OD-AF-47 ruling 5); the approval covers independence only, not the verdict, not the pin and not a ratification of any SHA. The formal decision file (next free id OD-AF-55) and the decision-register row are Operator-tier paths and are added in the next Operator-tier pull request; this record signs nothing on the Operator's behalf.

## Verdict and evidence

Verdict text (verbatim, unchanged): [`AFS_W6_11_B6_M3_G6_evidence/B6_AUDIT_VERDICT.md`](./AFS_W6_11_B6_M3_G6_evidence/B6_AUDIT_VERDICT.md). The verdict text says the Operator ruling was pending when it was written; it is kept as written. Evidence is beside it in `AFS_W6_11_B6_M3_G6_evidence/`. This is audit run 2: the proof files of run 1 were lost with its worktree and nothing of run 1 is evidence. The CI artifact of replay run `51553970662` is not copied; it is identified by name `ebh7-p03-l3-9d91c8120c83b6de36e1d7f164f78e351ee97002` and digest `sha256:22afb7b62a784627ea5b4b51e85f4f70ed9c6f651b52b19cc85d21b7e28e0dfc`.

Numbers checked against the committed JUnit by the recorder (parsed `junit.xml`): 766 testcases, 757 passed, 9 skipped, 0 failures, 0 errors, 766 distinct ids. Equal to `junit-summary.json`, `pytest.log` (`757 passed, 9 skipped, 1 warning in 629.30s`) and `pytest.exit` 0.

## Auditor's conditions (verbatim)

1. Product tree = G2 ac333eac83a428f0db1f986fe63234cfb826320f: MET. G2 is an ancestor of F (exit 0); `git diff --quiet G2 F -- intergrax agents applications scripts .github pyproject.toml uv.lock` exit 0; the same G2..HEAD exit 0.
2. Replay recorded on development: MET. PR #2308 (head 35ee34d8cd) is merged as b66a4797bb, on origin/development after re-fetch. MANIFEST `last_replay` and `L3_REPLAY_RECORD.md` name run 51553970662, 766 tests / 757 passed / 9 skipped / 0 failed / 0 errors, TEST = EVIDENCE = F, replay head 280bb9eb19. Values equal my gh reads, the CI JUnit and my own JUnit.
3. Known-red register: MET. 57 rows; red_class FIXED 38, PROVEN-ENV 8, OUT 6, PENDING-ENV 5. All 38 FIX-disposition rows are FIXED. No UNKNOWN and no EXPECTED-RED row.
4. Pin authority (statement of fact, no MET/NOT MET): under specification section 1.8a rule 3 (OD-AF-51) the delegate may pin M3 only after an independent B6 PASS and the section 1.8 checkpoint at the M3 SHA. G2 ac333eac83 is recorded as pinned by the delegate under OD-AF-51 (OD-AF-50 record), not ratified by the Operator. The M3 pin is pending this verdict and that checkpoint; its absence is not a defect.

## Auditor's findings (verbatim)

- FAIL findings: none.
- Notes:
  1. CI ran on Linux, the audit on Windows; identical outcomes and skip messages.
  2. The known-red register holds 5 PENDING-ENV rows (KR-52..56) and 6 OUT rows. This verdict claims no PROVEN-ENV for the pending rows and does not judge the OUT rows.
  3. Some F10 evidence cells are display-truncated in the markdown; the full node lists are verified by the F10 gate tests, not by my parser.
  4. This audit does not run or claim the section 1.8 checkpoint (governance test set and full quality gate) at F.
  5. The C2, C3 and C4 class checks above are samples, not a row-by-row re-derivation.

## Scrubs and byte changes

1. `junit.xml` (9 places): the auditor's absolute worktree path was replaced by `<repo>/`, written as `&lt;repo&gt;/` so that the XML stays well formed.
2. `pytest.log` (2 places): the same absolute worktree path (warning line and JUnit path line) was replaced by `<repo>/`.
3. `compare_with_ci_junit.txt` and `pytest.log` were not valid UTF-8 (cp1252 bytes); both were decoded as cp1252 and written as UTF-8 with no other change.
4. Line endings were normalised from CRLF to LF where present.
5. No e-mail address or real name was found in the committed files; no JSON field was removed. The GitHub login in repository URLs and the runner host name in `junit.xml` are kept.

6. The auditor's scripts `compare.py` and `f10_check.py` are committed as `compare.py.txt` and `f10_check.py.txt` (the repository convention for archived evidence scripts); only the names change, the content is byte-identical to the auditor's files.

No other content was changed. `SHA256SUMS.auditor.txt` is the auditor's original `SHA256SUMS.txt`, byte for byte; `SHA256SUMS.txt` was regenerated by the recorder over the committed files.

Entries of the auditor's list that are not committed (CI-side copies, the CI artifact and bulk logs): `STARTED.txt`, `ci_artifact.zip`, `ci_artifact/executable-identity.txt`, `ci_artifact/f10-attestation.exit`, `ci_artifact/f10-attestation.json`, `ci_artifact/f10-attestation.log`, `ci_artifact/immutable-git-objects.txt`, `ci_artifact/immutable-pre-pytest.txt`, `ci_artifact/junit-summary.exit`, `ci_artifact/junit-summary.json`, `ci_artifact/junit-summary.log`, `ci_artifact/junit.xml`, `ci_artifact/meta.txt`, `ci_artifact/pytest.exit`, `ci_artifact/pytest.log`, `ci_artifact/skip-disposition.exit`, `ci_artifact/skip-disposition.json`, `ci_artifact/skip-disposition.log`, `gh-run.log`, `uv_sync.log`.

Committed files whose digest differs from the auditor's list (scrubbing, re-encoding, line endings): `compare_with_ci_junit.txt`, `f10-attestation.json`, `f10-attestation.log`, `f10_check.txt`, `f10_gate_nodes.txt`, `f10_rows.json`, `junit-summary.json`, `junit-summary.log`, `junit.xml`, `known_red_counts.txt`, `pytest.log`, `skip-disposition.json`, `skip-disposition.log`, `verify-git-clean.txt`, `verify-git-objects.txt`, `verify-identity.txt`, `verify-manifest-pins.txt`, `verify-replay-disk.txt`.
