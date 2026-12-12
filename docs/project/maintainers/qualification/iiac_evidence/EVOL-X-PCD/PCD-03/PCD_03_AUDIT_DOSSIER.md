# EVOL-X post-closure delta PCD-03 - independent audit dossier

- Ticket: none (Operator chat order, post-ticket policy). Route: independent audit, then publisher, then certifier, as
  for PCD-01 and PCD-02. The order was relayed to this session by its orchestration session.
- Auditor: `subagent:independent-quality-auditor:PCD-03` (agent `independent-quality-auditor`), read-only on code
  and tests. Author of none of the audited commits.
- Implementer sessions under audit: `implementer:T-IGX-390-A` (1ca20aa8d, PR 1175); PR 1208 (20d3a9139) and PR 1221
  (25f5c66e5) (M-002 C-04, branches `refactor/m002-c04-getattr-tests-scripts` and
  `refactor/m002-c04-getattr-tests-part2`) record no implementer session id.
- Independence disclosure: this session was dispatched by the orchestrator session that also prepared the publication
  branch `igx/evolx-pcd03` and the ancestry merge 807c2a5c5; that session authored none of the audited commits
  (PCD3-F06).
- Pre-designated certifier session: `subagent:certification-governance-agent:PCD-03`.
- Audited SHA X (`delta_audited_sha`): `ba89d3ece774ab2df3c5bb25bfc5780fb24b10b5` (worktree
  `_wt/intergrax/evolx-pcd03-audit`, branch `igx/evolx-pcd03-audit`).
- Base (`audited_implementation_sha` of the closed EVOL-X manifest): `3c4a641b3e48a13f437e830a0562e2a80b03aabb`.
- Verdict: **PASS_SCOPED** (scope: the six paths of `audit_scope.json`; no blocking finding).

## Delta derivation

`git diff --no-renames --name-status 3c4a641b X` over the `audited_implementation_sha` prefixes of
`EVOL_X_AUDITED_SCOPE` lists twelve files. Three are the PCD-01 paths (`git diff ae71b803f X` empty) and three are the
PCD-02 paths (`git diff 47952a9ef X` empty). The remaining six, as expected in the brief, are the audited delta:

- `testing_support/change_safety/assess/deployment_safety.py` (1ca20aa8d; `getattr(facts, key)` -> `optional`)
- `testing_support/change_safety/assess/workflow_evolution.py` (1ca20aa8d; `getattr(change, key)` -> `optional`)
- `testing_support/change_safety/contracts/artifacts.py` (1ca20aa8d; three SHA-length validators read fields directly)
- `testing_support/change_safety/discovery/extractors.py` (1ca20aa8d; three getattr calls -> direct attributes)
- `tests/qualification/evol_x/adapters/compat_x.py` (25f5c66e5; `getattr(module, name)` -> `optional`)
- `tests/qualification/evol_x/gates/test_evol_x_dossier_triggers.py` (20d3a9139 and 25f5c66e5; call-name expression)

The `evidence_publication_sha` prefix (`evol_x_p03_independent_replay/`) is unchanged since bbf3e33bc.

## Equivalence of the replacements

At X, `optional(obj, name)` is `getattr(obj, name)` and re-raises `AttributeError`; `optional(obj, name, default)`
returns the default only on `AttributeError`, like three-argument `getattr` (1ca20aa8d also reduced the bridge to
plain `getattr`). Per site:

- `deployment_safety._value`, `workflow_evolution._matches`, `compat_x.schema_for`: no default, so identical values,
  identical `AttributeError` on a missing key, module `__getattr__` still honoured.
- `artifacts.py`: the name list becomes (name, value) pairs over the same declared pydantic fields, in the same order
  and with the same message. Measured identical on the committed bundle files and on every short, missing and `None`
  SHA variant. `M09HumanDrillArtifact` is the same pattern, checked by inspection only (PCD3-F03).
- `extractors._docstring_nodes`: guarded by `isinstance` to node classes that all have `body`.
  `_collect_handlers`: both callers pass only `FunctionDef`/`AsyncFunctionDef`; the annotation narrows to that.
- Dossier test: `ast.Name` is the only expression class with an `id` field, so the new default equals the old one.

Old (B) versus new (X) probes: 0 differences over 15548 files (extractors), 653107 call nodes (dossier expression),
384 deploy and 128 workflow combinations, 8 COMPAT-X registry entries.

## Gate tests

The only test file in scope keeps both assertions unchanged; only the expression that builds the call-name set
changed, and it yields the same set. Its new `intergrax` import is in the test file, not in the parsed dossier module.
No assertion is removed or weakened.

## Certified claims, LIM-01..10, FRZ-EVOL-01..10

No commit below `iiac_evidence/EVOL-X` or `qualification/evol_x` since 47952a9ef, so manifest limitations and
certification-record dispositions are as certified.

| Item | Effect of the delta |
|------|---------------------|
| LIM-01 | Holds. Exclusions, populations and node set unchanged |
| LIM-02..05 | Hold. No M-09, M-03, test-ownership or rollback computation changed; M-03 arcs A5/A6 pass at X (PCD3-F01) |
| LIM-06 | Holds. Frozen-core registry and `extension_safety.py` untouched |
| LIM-07 | Holds. Trigger code untouched; the new import edges change live digests, so triggers fire as designed (PCD3-F01) |
| LIM-08 | Holds as a historical statement; VL3 pin unchanged since PCD-02 |
| LIM-09, LIM-10 | Hold. Replay platform and assurance level unchanged |
| FRZ-EVOL-01..10 | Hold. Deploy (FRZ-07) and workflow (FRZ-05) verdict tables give identical outputs; no disposition edited |

The delta touches no inventory construction, metric measurement or verdict code, so certified metrics are not
affected and the full `tests/qualification/evol_x` run was not required and was not run. PR 1175 merged without a
completed test run; this audit supplies the delta test evidence (PCD3-F02).

## A-11 lane

The preflight changed once since PCD-02 (1ca20aa8d, `_loaded_module_paths`), equivalently (PCD3-F04). At X the
preflight fails with: PCD-02 entry rejected (`audit_publication_sha` cb1f4d9e5 is not a strict ancestor of HEAD;
nothing is cleared), and stale-audit lines for `deployment_safety.py` and `compat_x.py`, plus B-00.

Ancestry context (PCD3-F05): 807c2a5c5 on `igx/evolx-pcd03` merges cb1f4d9e5 into X with a tree identical to X's
(ac2e0c36e). The six indexed PCD-02 files are byte-identical at X and at cb1f4d9e5; `EVIDENCE_INDEX.json` is absent
at cb1f4d9e5, and at X its sha256 equals the register `evidence_index_digest`.

## Tests

200 passed, 1 skipped, 0 failed, exit 0 (gate, FRZ-05/07 and M-03 files for the six modules, `attribute_access` unit
tests, PCD lane and W402-02 tests). VL3 `--check` OK (292). Exact commands and probes in `test_matrix.txt`.

## Findings

`findings.json`: 0 blocking. LOW: PCD3-F02 (no implementer test run for PR 1175), PCD3-F07 (handoff signature and
certifier session id are pre-publication steps). INFO: PCD3-F01, F03, F04, F05, F06.

## Conditions for the publisher and certifier

1. A session commissioned by the Operator completes the Operator section of
   `IIAC_SESSION_HANDOFF_RECORD_EVOL_X_PCD_03.md` before publication; all other auditor files are committed
   byte-unchanged.
2. The certifier uses session id `subagent:certification-governance-agent:PCD-03`.
3. If any covered path changes on `development` before merge, this audit is void.
4. The PCD-02 entry admits only when its `audit_publication_sha` is an ancestor of HEAD; that is outside this audit.
