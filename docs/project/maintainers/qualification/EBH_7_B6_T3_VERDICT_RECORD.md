# B6 verdict: PASS at T3 (AFS-W7-05-P272, AFS-W6-11)

Transcribed by the orchestrator from the independent auditor's hand-back (the auditor session was read-only and could not write files). The auditor produced none of the audited evidence or records. AI auditor; the independence ruling for this candidate is pending (OD-AF-55 names an earlier SHA only).

Candidate: T3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8`, judged at development `cdadac49d8fe0e65351d2b0b55370f6900c45a3c`. G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`.

| Point | Result | Evidence |
|---|---|---|
| Preliminaries | PASS | T3 ancestor of origin/development; G2 ancestor of T3; tree of T3 `ef370af6264c…` equals the records |
| 1 Replay run 51930252239 | PASS | workflow_dispatch, ref development, head `cdadac49d8`, attempt 1; job `ebh7-p03-l3-qualification` success; inputs test SHA = evidence SHA = T3; JUnit parsed by the auditor: 769 cases, 760 passed, 9 skipped, 0 failed, 0 errors; pytest, F10 attestation, JUnit summary and skip disposition exit 0; F10 attestation PASS (71 nodes, 0 problems); artifact sha256 `d4a4d2947be9ea8c8e67e7b8aeff66638e969004e127b36505e6964854237b68` equal to GitHub's digest; 9 of 9 skips registered, all 11 evidence nodes passed in the same JUnit |
| 2 Identity and held paths | PASS | T3 to head: 10 changed paths, 0 violations (allowlist logic executed from T3 and from head in memory; the run's own step printed `executable_tree_identity=PASS`); `git diff --name-only G2 T3` on held paths: 0 lines |
| 3 Digests | PASS | 14 of 14 sha256 values recomputed from git objects at head, 0 mismatches. Observation: the file's `HEAD` field `25d65dde10` is a branch commit, not an ancestor of development; it records where the file was generated and is not a pin |
| 4 C4 rules and mechanism count | PASS | 15 rules, each an exact path, legitimate classification, no loosening; unknown paths still block. Count 241 is a faithful registry count (three files added, two removed under `integrations/registry/`, all in G2); assertion still strict equality |
| 5 Records | PASS | MANIFEST, replay records and ladders name T3; no claim of a B6 verdict or an M3 pin at T3. Owed: run 51930252239 not yet recorded; `last_replay` still PENDING |
| 6 No open FIX row | PASS | known-red register: 57 rows: 38 FIXED, 8 PROVEN-ENV, 6 OUT, 5 PENDING-ENV; no open FIX, UNKNOWN or EXPECTED-RED-UNTIL row; KR-09 FIXED |

## Row signed by the auditor

| AFS-W6-11 independent B6 audit (AFS-W7-05-P272) | `ef79ae447d20f71099aea0a045c25c93f777cbe8`, judged at `cdadac49d8fe0e65351d2b0b55370f6900c45a3c` | PASS | Replay run 51930252239: 769 tests, 760 passed, 9 skipped (all registered, evidence nodes passed), 0 failed; F10 attestation PASS (71 nodes); artifact sha256 `d4a4d2947be9ea8c8e67e7b8aeff66638e969004e127b36505e6964854237b68`. Identity violations T3 to head: 0. Held paths equal G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`. Digests 14/14. C4 rules 15/15 exact-path and legitimate; mechanism count 241 faithful. Open FIX rows: 0; EXPECTED-RED-UNTIL rows: 0. Not an M3 pin, not a B6 acceptance, no global FRZ PASS. AI auditor; independence ruling for this candidate pending. |

## For the Operator (not decided by the auditor)

1. Independence of an AI auditor for this candidate.
2. FCS and M3 pins, and B6 acceptance.
3. The five PENDING-ENV rows (KR-52 to KR-56).

## Not checked

No pytest suite run; the 769-test profile not re-run; the section 1.8 checkpoint at T3 and the OUT rows not audited. The verdict holds only while development differs from T3 in allowlisted paths.
