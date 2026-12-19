# EVOL-X post-closure delta PCD-02 - independent audit dossier

- Ticket: `T-IGX-385-A`. Route: that of `T-IGX-101-A` (independent audit, then publisher, then certifier). The
  Operator commissioned the audit in chat; the commission was relayed to this session by its orchestration session.
- Auditor: `local_254d2c6c-88e8-408d-9646-89669e421677` (agent `independent-quality-auditor`), read-only on code and
  tests. Author of neither audited commit.
- Implementer sessions under audit: `local_ab7cef82-48bb-44e6-b4ab-86b0eaad0b05` (`T-IGX-150-A`, a0ab4a8f9, PR 1073)
  and `local_7d84470a-b29a-4733-a7b3-3028b5653c9e` (`T-IGX-640-A`, b933b5605, PR 1117).
- Independence disclosure: this session was started by `local_7e15d480-d33f-4872-9038-9f34a6df81bf`, which is itself a
  child of the `T-IGX-150-A` implementer session (PCD2-F05).
- Pre-designated certifier session: `session:certification-governance-agent:PCD-02`.
- Audited SHA X (`delta_audited_sha`): `47952a9ef70d69d54717064cbc2fc76f18938f93` (worktree
  `_wt/intergrax/evolx-pcd02`, branch `igx/t-igx-385-a-evolx-pcd02`).
- Base (`audited_implementation_sha` of the closed EVOL-X manifest): `3c4a641b3e48a13f437e830a0562e2a80b03aabb`.
- Verdict: **PASS_SCOPED** (scope: the three paths of `audit_scope.json`; no blocking finding).

## Delta derivation

`git diff --no-renames --name-status 3c4a641b X` over the `audited_implementation_sha` prefixes of
`EVOL_X_AUDITED_SCOPE` lists six files. Three are the PCD-01 paths; `git diff ae71b803f X` over them is empty. The
remaining three are the audited delta:

- `testing_support/change_safety/evidence/p03.py` (a0ab4a8f9; 1 line changed)
- `tests/qualification/evol_x/gates/test_evol_x_p03_integrity.py` (a0ab4a8f9; 36 insertions, 0 deletions)
- `tests/qualification/evol_x/data/evol_vl3_execution_manifest.v1.json` (b933b5605; 3 insertions, 1 deletion)

The `evidence_publication_sha` prefix (`evol_x_p03_independent_replay/`) is unchanged since bbf3e33bc. The raw
diff from 3c4a641b shows that directory as changed only because its base is the later evidence publication.

## Evidence reading through git (p03.py)

The change adds `-c core.longpaths=true` to the argv of `_git`, the single git entry point of the module (HEAD,
blob reads, ancestry). The setting only lifts a Windows path-length limit; it does not change which object a
`<ref>:<path>` names, and it applies no filter or conversion to blob bytes.

- Not weaker: a failed read still returns `None`, and every caller still treats `None` as missing. Digest, binding,
  ancestry and verdict checks are untouched.
- Measured: all 29 bundle blobs are byte-identical under the old and the new reader at X and at bbf3e33bc;
  `verify_mode_a` returns 0 problems with both; an absent path and an unknown ref return `None`.
- The only behaviour difference observed is the intended one: a blob whose `<sha>:<path>` exceeds MAX_PATH was
  reported as unreadable (exit 128) and is now read.

## Gate tests

Both tests are additions; no existing assertion is edited or removed. One pins the argv prefix on every platform;
the other reads a real committed blob beyond MAX_PATH and is non-vacuous on this host (PCD2-F03).

## VL3 pinned node-id list

Base: 290 ids. X: 292 ids. No id removed, none reordered, no duplicate; the added ids are exactly the two new tests.
`exclusions`, `excluded_populations`, collect command and profile are unchanged. `--check` against collect-only
passes. The list grows the T3 execution set and the selection input set (a superset), so it cannot hide a test.

The certified replay bundle keeps its own 290-node test execution manifest bound to TEST_EXECUTION_SHA; the P03
verifier checks the bundle against that copy, not against the live pin. The digest change fires trigger T6 for any
baseline accepted earlier (PCD2-F01), which is the designed behaviour.

## Certified claims, LIM-01..10, FRZ-EVOL-01..10

No commit below `iiac_evidence/EVOL-X` or `qualification/evol_x` since ae71b803f, so manifest limitations and
certification-record dispositions are as certified.

| Item | Effect of the delta |
|------|---------------------|
| LIM-01 | Holds. Conservative-full exclusions unchanged; DIM-B and RC-7 exclusions unchanged; the node set only grows |
| LIM-02..05 | Hold. No M-09, M-03, test-ownership or rollback code touched |
| LIM-06 | Holds. Frozen-core registry and `extension_safety.py` untouched |
| LIM-07 | Holds. Trigger code and table untouched; FRZ-EVOL-10 tests pass; T6 note in PCD2-F01 |
| LIM-08 | Holds as a historical statement (290/290 at 06a459afb); see PCD2-F02 |
| LIM-09, LIM-10 | Hold. Replay platform and assurance level unchanged |
| FRZ-EVOL-01..10 | Hold. Bundle evidence rows unchanged and read identically; no disposition edited |

The delta touches no inventory construction, metric measurement or verdict code, so certified metrics are not
affected and the full `tests/qualification/evol_x` run was not required and was not run.

## A-11 lane

`evol_x_closure_publication_preflight.py` is unchanged since ae71b803f; the PCD lane audited in PCD-01 is the lane
that will admit this audit. One test in `test_evol_x_closure_preflight_b4.py` changed since (PCD2-F04). At X the
preflight fails only with A-11 on this delta (plus the consequential B-00).

## Tests

144 passed, 0 failed, exit 0 (EVOL-X P03, VL3 manifest, closed-world, selection, trigger and FRZ-08/10 files, the
tier-gate unit file and the PCD lane tests). Exact commands and probes in `test_matrix.txt`.

## Findings

`findings.json`: 0 blocking. LOW: PCD2-F02 (new ids outside certified evidence), PCD2-F03 (long-path test is
host dependent), PCD2-F06 (handoff signature and certifier session id are pre-publication steps). INFO: PCD2-F01,
F04, F05.

## Conditions for the publisher and certifier

1. A session commissioned by the Operator completes the Operator section of
   `IIAC_SESSION_HANDOFF_RECORD_EVOL_X_PCD_02.md` before publication; all other auditor files are committed
   byte-unchanged.
2. The certifier uses session id `session:certification-governance-agent:PCD-02`.
3. If any covered path changes on `development` before merge, this audit is void.
