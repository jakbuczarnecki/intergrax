# AFS-W7-05 fourth row rulings at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Transcribed by the AFS-W7-05-P439 recorder on 2026-12-30. The ruling is that of an independent reviewer sub-session, item P438,
given on 2026-12-30 as an **advisory pre-review by reading only**. The recorder rules on nothing, changes no status cell and
ratifies no pin. M3 is `af686cd497310f2133eae49caac86428a2a77546`.

## Rulings

| Row | Verdict | Basis | Settler named by the reviewer |
| --- | --- | --- | --- |
| FRZ-03 | **CLOSED** | [module results](AFS_W7_05_FRZ03_MODULE_RESULTS_M3.md) :34-54 and :60-80 supply the mapping; three JUnit files, 111 + 90 + 167 = 368, 0 failed, errors or skipped; all 21 previously unresulted nodes pass; the selection has no `ebh_7` or `compat_x` module | none |
| HRN-02 | **REFUSED** | Section 8 is truthful where checked, but its own table ([harness records](AFS_W7_D1_HARNESS_FINAL_RECORDS.md) :539-566) shows run evidence not established at M3 for rows B, D, I, L, N, O, R, S, X, Z (B, R, Z have changed inputs). The T4 standard was per-row run references with JUnit sha256. No Operator decision covers the gaps | the targeted runs plus the row S record, then fresh independent confirmation leading to a declared residual under OD-AF-29 R21h and OD-AF-47 ruling 7; alternative: an Operator RESIDUAL decision |
| SEC-05 | **REFUSED** (narrowly) | The static half of the equivalence is confirmed (the runtime closure of 86 entries has none of the 36 changed files; the plugin is import-only; the 14 collection-imported files have only imports, definitions and constants at module level). The dynamic half was not reviewable (no committed script or output, Windows, stubs, no plugin). The only M3 run is 1 passed, 11 skipped. Rule 4 forbids downgrading a security test | committed trace evidence, then independent confirmation carrying T4 replay run 52013211953 under OD-AF-85 point 5; alternatives: one Linux root replay (Operator authorisation) or an Operator RESIDUAL decision |
| DOC-01 | **FAIL** (LOW) | The repair is confirmed against `intergrax/integrations/contracts/base.py:22-51` and `providers/layout.py`; one table row is left at `INTEGRATIONS_provider_catalog.md:822` | the one-line edit; the row then closes on the repair, bound as "M3 code plus canonical docs at the repair commit" |

Coverage limits stated for FRZ-03: the runs were at `325a485923` (non-docs identical to M3 per the record); modules 2 and 5 are
established by arithmetic from run 52577791260.

## Findings

| Severity | Finding |
| --- | --- |
| MEDIUM | Scorecard run evidence gaps (HRN-02) |
| MEDIUM | The SEC-05 trace is not reproducible from committed material |
| LOW | `INTEGRATIONS_provider_catalog.md:822` |
| LOW | Checklist cell at :291 cites `026479a8` (DF-294) |
| LOW | The FRZ-03 runs read documents of HEAD |
| LOW | `docs/project/technical/guides/HARNESS_ENVIRONMENT.md:105-106` names `lab_json` in preset rows (not a category claim; noted only) |

## Counters as stated by the reviewer

Closed 180, declared residual 31, refused 2 (HRN-02, SEC-05), FAIL 1 (DOC-01), Operator-answered 6, W8 5; total 225.

## Not verified by the reviewer

Git identity and diffs; sha256 digests; raw CI JUnit; most of scorecard 8.3 and all of 8.1 and 8.2; the selection manifest
enumeration; the SEC-05 trace itself and lazy imports inside product modules; whether `docs/project/architecture/**` is inside the
post-M3 allowed change set (invariant I-2); the Operator chat.

## Recorder facts added with this record (P439, no ruling)

Evidence added after the ruling, in the same change: scorecard [section 8.6](AFS_W7_D1_HARNESS_FINAL_RECORDS.md),
[SEC-05 facts](AFS_W7_05_SEC_05_EQUIVALENCE_FACTS_M3.md) (appended section) and the
[DOC-01 repair note](AFS_W7_05_DOC_01_REPAIR_M3.md) (appended section). None of it has been independently reviewed.

### Non-documentation tree

At branch base `c9eeb21e3a89ee5b5686108c35c5b21e4d9f88f9`,
`git diff --stat af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':(exclude)docs'` is empty.

### Invariant I-2: is `docs/project/architecture/**` inside the post-M3 allowed change set?

**No.** Only two files under that directory are allowed.

- `ARCH_FREEZE_DELIVERY_SPECIFICATION.md:78`: after final M3 only the EBH-7 allowlist may change, and
  `executable_identity_violations(M3, HEAD)` is empty.
- `tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py:1685-1692` applies `_path_allowed` of
  `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` (loaded at :1677-1682).
- The allowlist: prefixes at :20-24 (`docs/project/maintainers/qualification/`, `.github/`, the verifier script); exact paths at
  :25-43, which include under `docs/project/architecture/` only `PLATFORM_FOUNDATION.md` (:39) and `DEPENDENCY_OWNERSHIP.md`
  (:41); `_path_allowed` at :46-50.

Applying `_path_allowed` to `git diff --name-only M3 c9eeb21e3a` (100 paths) rejects 7, so the set was **already not empty at the
branch base**, before this change:

- `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md`
- `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md`
- `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md`
- `docs/project/capabilities/plan/SCENARIO_FACTORY.md`
- `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`
- `docs/project/technical/guides/AGENT_CREATION_GUIDE.md`
- `docs/project/technical/guides/HARNESS_ENVIRONMENT.md`

The DOC-01 edit of this change is in the first of these files. The check is the path rule only; the gate test itself was not run.
