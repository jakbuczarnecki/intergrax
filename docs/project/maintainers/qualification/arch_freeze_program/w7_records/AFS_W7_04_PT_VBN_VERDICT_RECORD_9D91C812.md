# AFS-W7-04 PT-VBN verdict record at 9d91c8120c

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-04; N5 input).

## Subject

- Audited SHA: `9d91c8120c83b6de36e1d7f164f78e351ee97002`, the M3 candidate. M3 is not pinned. The verdicts below are the AFS-W7-04 verdicts only if M3 is pinned to exactly this SHA.
- G2: `ac333eac83a428f0db1f986fe63234cfb826320f`. Previous M3: `026479a835588a281517cf302e390e6770b725bc`.
- Audited artifact: [`AFS_W5_10_VBN_DOSSIER_FINAL.md`](../AFS_W5_10_VBN_DOSSIER_FINAL.md), sections 2.1-2.7 and the SQLite annex.
- AFS-W7-03 is a dependency of AFS-W7-04 and is audited separately.
- Full text and evidence: [`AFS_W7_04_9D91C812_evidence/`](AFS_W7_04_9D91C812_evidence/PT_VBN_INDEPENDENT_VERDICT_9D91C812.md), digests in `SHA256SUMS.txt`.

## Runs at the audited SHA

| Run | What | headSha | Conclusion |
| --- | --- | --- | --- |
| `51553964131` | `ci pt_v03 @ 9d91c8120c` (harness_01 134/0/0/0, ebh_5 248/0/0/0) | `280bb9eb19af1df634258d7ad1ae82231a984025` | success |
| `51549501975` | ENT-AUDIT-X FULL, 91/91 executed, 0 skipped, PASS, certifying | `9d91c8120c` | success |
| `51549507150` | ENT-AUDIT-X FREEZE, 91/91 executed, 0 skipped, PASS, certifying | `9d91c8120c` | success |
| `51553389970` | `ci full`, attempt 2 (attempt 1 failed at container initialization of one shard) | `9d91c8120c` | success |
| `51549521490` | `ci full`, earlier run; 1 failed (L3-R8), 8106 passed, 3 skipped | `9d91c8120c` | failure |

- The `headSha` of `51553964131` is the dispatching ref. The job log checks out the audited SHA, `qualification_sha.txt` names it, and the two SHAs differ only under `docs/`.
- Artifact digests: `run_artifact_digests.txt`. Enterprise audit manifest digest `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`. The audit reports carry the limitations "FRZ-PRD live qualification dimension remains OPEN" and "Historical gate PASS at scoped SHA does not imply current-HEAD PASS".
- Local runs (2, the allowed budget): semantic matrix 11 passed, 1 failed; EBH-5 behavioral v2 plus reachability 89 passed, 3 failed. Red cause key: `VBN-REACHABILITY` and three `relational_store` cases, tree of `9d91c8120c`, `ModuleNotFoundError: No module named 'duckdb'`, Windows 11 worktree environment synced without the `dev-ci` extras. Not repaired, not re-run. The same check is green in both certifying runs.

## Delta reading

- G2 to the audited SHA: no change under `intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`.
- Previous M3 to the audited SHA, VBN inputs: registers, check manifest, `tests/qualification/ebh_6/` and `uv.lock` unchanged; three test files changed under `tests/qualification/`; the dossier text changed; one SQLite register file changed (`sqlite_idempotency_store.py`, fail closed); other product changes under the VBN paths add no new vendor import, SQLite connect or `lab()` site. See `delta_reading.txt`.
- The verdicts are re-derived at the audited SHA, not carried from the earlier record.

## Operator rulings relied on

[`OD-AF-26`](../operator_decisions/OD-AF-26-W7-04-VBN-RULINGS-2026-12-19.md): R1 (SQLite single writer), R2 (in-memory graph defaults), R3 (`LLMProfile.lab()` recorded limitation; `DEFAULT_MODEL` N/A; RAG default fails closed; A4-018 fixed), R4 (V-01 to V-04), R5 (two extensibility promises withdrawn). Sandbox providers not claimed (OD-AF-18, as cited by the dossier).

## Independent verdict

| Section | Artefact | Verdict | Remaining |
| --- | --- | --- | --- |
| 2.1 | Vendor/backend inventory | PASS | none on the counts (48/17/4 recounted) |
| 2.2 | Core hardcoding findings register | PASS | no gate inspects for silent fallbacks; `lab()` limitation (R3) |
| 2.3 | Replaceability matrix | PASS | none found |
| 2.4 | Fixed substrate registry | PASS | scoped only; two INTERNAL rows still read promise `yes` (R5) |
| 2.5 | Reachability / production path | PASS | over-approximation; old sandbox figure not re-measured |
| 2.6 | Behavioral qualification | PASS | none found (56 bindings passed at the SHA) |
| 2.7 | Current-head rollup | PASS | none; local 11 passed in the first run, the twelfth passed in the addendum re-run (not one 12-module invocation) |

## SQLite annex

PASS, scoped by OD-AF-26: 54 register rows equal 54 discovered paths (5 adapter / 24 fixed substrate / 25 internal), effective gate 12 passed in both certifying runs. The L3-R8 `disk I/O error` is a two-process race on a fixed-substrate file, outside the single-writer claim. Its cause is not established and this verdict does not cover cross-process behaviour.

PT-VBN VERDICT: 7/7 PASS 9d91c8120c83b6de36e1d7f164f78e351ee97002

## Recorded gaps

| # | Gap | Severity | Blocks 7/7 |
| --- | --- | --- | --- |
| 1 | `VBN-SILENT-FALLBACK` runs CONFIG-X reconciliation tests and inspects no fallback; other VBN check names are also broader than their nodes (`VBN-REACHABILITY` runs behavioral v2, `VBN-INVENTORY-DRIFT` shares the node of `ENT-A-VBN-01`, `VBN-CORE-HARDCODING` checks a register count) | MEDIUM | no |
| 2 | Silent Ollama fallback `LLMProfile.lab()` on live routing (R3, DF-055) | MEDIUM | no |
| 3 | `field_resolvers.py:276` assigns `lab()` on explicit clear; not named by R3 | LOW | no |
| 4 | Promise `yes` still derived for two INTERNAL rows (R5) | LOW | no |
| 5 | 28 of 54 SQLite files without a version token; older rows not reviewed store by store; V-01 to V-04 (R4) | LOW | no |
| 6 | No per-touchpoint guard; multi-process, multi-instance and 14400 s soak outside the claim | LOW | no |
| 7 | L3-R8 intermittent `disk I/O error`, cause unproven (DF-128 class) | LOW | no |
| 8 | No workflow runs the 12 semantic wrapper modules; locally all 12 passed across two invocations, not in one | LOW | no |

## Dossier edits owed by a producer

No dossier was edited. Line numbers refer to `AFS_W5_10_VBN_DOSSIER_FINAL.md`.

1. Lines 5, 13, 96: add the re-verification at `9d91c8120c` / G2 `ac333eac` with a link to this record, only after the M3 pin.
2. Lines 45-46 and 163: A4-018 and PDC-D3-R019 still read as open; OD-AF-26 R3 classifies them.
3. Lines 48 and 95: `prohibited_unresolved` reads "not measured"; the certifying runs at the audited SHA assert 0 over the register.
4. Line 72: add that R5 withdrew two promises and that the inventory still reads `yes`.
5. Line 94: state what `VBN-REACHABILITY` executes and that no workflow runs the semantic wrapper matrix.

## What this record does not claim

- No M3 pin, no acceptance of AFS-W7-04, no N5, no row status (FRZ-RPL-01 to 04 unchanged), no freeze.
- No qualification of multi-process, multi-instance, live production or live vendor behaviour.
- No closure of DF-055, DF-128 or any finding.

## Addendum: local re-run of the four red nodes

Spec section 1.8a rule 6: the recorded cause (environment without the `dev-ci` extra) was fixed and only the four red nodes were repeated. The first-run red result above stays as recorded.

- Environment change: extra `dev-ci`. `uv run --extra dev-ci python -c "import duckdb; print(duckdb.__version__)"`: exit 0, `1.5.6` (17 packages installed). Code and tests: tree of `9d91c8120c`.
- Run 1: `ENT_AUDIT_X_SEMANTIC=1 uv run --extra dev-ci pytest "tests/qualification/ent_audit_x/acceptance/test_ent_a_vbn_reachability.py::test_acceptance_vbn_reachability_semantic_gate" -rs -v --basetemp=.tmp/pt/a1 --junitxml=.tmp/session/w7-04-p01/addendum_run1.xml`: exit 0, 1 passed, 0 failed, 0 skipped.
- Run 2: `uv run --extra dev-ci pytest F::test_ebh5_pkgc_v2_relational_sqlite_duckdb_dual_slug "F::test_ebh5_pkgc_v2_dual_slug_integration[integration.relational_store]" "F::test_ebh5_pkgc_v2_dual_slug_rpl_cde_equivalence[integration.relational_store]" -rs -v --basetemp=.tmp/pt/a2 --junitxml=.tmp/session/w7-04-p01/addendum_run2.xml`, with `F` = `tests/qualification/ebh_5/test_ebh_5_behavioral_package_c_v2.py`: exit 0, 3 passed, 0 failed, 0 skipped.
- Logs: `addendum_run1.log`, `addendum_run2.log` in the evidence directory; digests in `SHA256SUMS.txt`.
- Effect: the environment cause is confirmed and the `VBN-REACHABILITY` wrapper is now verified directly, not by inference. Row 2.7 stays PASS with its remaining note updated; the verdict line is unchanged.

## Auditor statement

Independent auditor session commissioned by the campaign orchestrator; authored neither the dossier nor any audited artifact; distinct from the PT-Q02 and ECAP 2.C auditors; the agent identifier is added by the recorder.
