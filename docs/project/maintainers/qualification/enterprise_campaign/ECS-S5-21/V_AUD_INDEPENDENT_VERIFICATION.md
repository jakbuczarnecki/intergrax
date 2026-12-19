# ECS-S5-21 (WB07): AUD independent verification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, instance ECS-S5-21, stage AUD only.
Auditor identity: agent role `igx-implementer` acting as independent auditor. It produced none of the DES, EXE, EVD or DIS artifacts; the dossier claims were not trusted and every number here was recomputed from git and the code.
Audit date: 2026-12-10. Audit tree: detached worktree at the run revision, plus `origin/development` (`9279d2474`) for the drift check.

## Overall verdict (bound to run revision `dda5f69752ca5635196ef65af27f6ad9818473b9`)

`PASS_WITH_CORRECTIONS`. The producer evidence is authentic, reproducible and preregistered correctly. Two producer dispositions are corrected by this audit (A2-043 and the scope of A4-034/A4-045); none is overturned in direction except A2-043, which is not "record present".

| Finding | AUD verdict | Producer disposition | Agreement |
|---|---|---|---|
| EQOA-A2-043 | CONFIRMED_SCOPED (evidence gap; no regression) | `RECORD_PRESENT_PENDING_AUD` | Corrected: no requalification record exists |
| EQOA-A2-049 | REFUTED (for resume directory prefixes; residual noted) | `REFUTED_AT_REV` | Agreed |
| EQOA-A4-034 | CONFIRMED_SCOPED | `CONFIRMED_DEFECT` + `EXACT_BLOCKER` | Agreed on duplication, corrected on "4 dormant" |
| EQOA-A4-045 | CONFIRMED_SCOPED | `CONFIRMED_DEFECT` + `EXACT_BLOCKER` | Agreed, count corrected 15 to 12 |

## 1. Preregistration integrity

| Check | Result |
|---|---|
| `PREREGISTRATION.sha256` against files on `origin/development` (`sha256sum -c`, three files) | 3 of 3 OK (`PREREGISTRATION.md` `e3fb4e27...`, `probes.py` `acb195b7...`, `_s5_probe_lib.py` `b4f844b1...`) |
| DES commit `a45aa6ecf` | 2026-12-10T18:46:43+01:00; adds `PREREGISTRATION.md`, `.sha256`, `probes.py`, `_s5_probe_lib.py` (first hash `c0a2064c...`) |
| Amendment commit `dda5f6975` | 2026-12-10T18:54:28+01:00 (parent is `a45aa6ecf`) |
| Valid run start (manifest, UTC) | 2026-12-10T17:55:06Z = 18:55:06+01:00, 38 s after the amendment commit; first attempt precedes it |
| Evidence files on `origin/development` | sha256 of `cmd1.log`, `cmd2.log`, `junit.xml`, `static_results.json` equal the manifest and `EVIDENCE.md` values |
| Amendment 1 content | `git diff a45aa6ecf dda5f6975` on `PREREGISTRATION.md`: one flag removed from `PT21` (`-p no:cacheprovider`) plus the appended Amendment 1 paragraph. `.sha256`: only the `PREREGISTRATION.md` line changed. `probes.py` and `_s5_probe_lib.py`: no diff. The oracle table is unchanged |
| Attempt 1 claim | `evidence_attempt1/cmd1.log`: `no tests ran`, `ERROR: Unknown config option: cache_dir`, exit 4. Verified; no test oracle was evaluated |
| Static output before and after amendment | `diff` of `static_results.json` between attempt 1 and the valid run: only the `head` field differs |

Verdict: the amendment fixes only the pytest flag defect. The static results were visible before the amendment, but `probes.py` and the oracles are byte-identical, so no probe or oracle moved after results were seen.

Limits of this check. The push time of the amendment hash cannot be proven from git alone (squash merge `9279d2474` replaced the branch history on `development`); the commit timestamps and the 38 s gap are consistent with the producer claim, not proof of it. The run tree was not identical to `origin/development` (18 files, manifest key `product_tree_diff_vs_origin_development`); none of them is in a probed path, and the drift check below uses the run revision as base.

## 2. Re-run at the run revision

Detached worktree at `dda5f6975`. One invocation per probe, no `-n`.

| Probe | Re-run result | Recorded result | Match |
|---|---|---|---|
| `ST21` (`probes.py`) | exit 0; `static_results.json` is identical (`==` on parsed JSON, head `dda5f6975...`) | exit 0, same verdicts | yes |
| `PT21` (six files, one invocation) | exit 0; 58 passed, 1 skipped in 96.28 s; the skip is `test_trace_x_p6_adversarial_bundle.py:69` (missing `TRACE_X_P6_PASS1` manifest) | exit 0, 58 passed, 1 skipped (116.66 s) | yes (counts and skip reason) |

The only deviation from the preregistered command: `-rs` was added (prints skip reasons) and `--junitxml` points outside the worktree. Neither changes which tests run or any oracle.

## 3. Findings, verified against code at `dda5f6975`

### EQOA-A2-043 (certified surfaces changed after closure, no requalification record): CONFIRMED_SCOPED

Proven:
- Baseline `258bbf6ab` (2026-11-15) resolves; `git log 258bbf6a..dda5f6975` on `intergrax/runtime/resilience`, `intergrax/runtime/execution`, `intergrax/llm_adapters/__init__.py`, `intergrax/memory/default_memory_control_plane.py` returns 27 commits (re-counted). 21 of them are dated 2026-12-07 to 2026-12-09, for example `1e973f3cb` (#1353, fail-closed admission), `fce15a595` (#1307), `c91e2c8ac` (#1286, admission boundary close), `aa88ff330` (#1163, admission thread release), `fa54a2345` (#1115, dependency admission thread). These touch the W4 admission and resilience area.
- The preregistered record search is a keyword co-occurrence (`requalif` together with `EBH-2[EGH]|HARNESS-W4`). Reading the nine hits: they are acceptance matrices, a requirement trace, a plan, an operator-decision list, a domain matrix, an audit report and an inventory. None records a requalification of the W4 permit/cancellation-race surfaces against the post-baseline delta. The nearest document, `docs/project/maintainers/qualification/ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_PARENT_RECERTIFICATION.md`, is bound to audited HEAD `e8b51e2a1` (2026-09-26), is an ancestor of `258bbf6ab`, carries the status "READY FOR AUDIT (not CLOSED)" and cannot cover any of the 27 commits. The search regex does not match "recertification", so that document is not even in the hit list; reading it does not change the result.
- `PT21` passes at the run revision (see section 2): decision-recovery and `harness_01` gates show no regression.

Not proven: any behavioural regression of the W4 surfaces. A green replay of six files is not a SHA-against-delta requalification.

Requalification decision: the A2-043 requalification record is NOT satisfied. `RECORD_PRESENT_PENDING_AUD` is withdrawn; the correct oracle label is `CONFIRMED_RECORD_GAP` (evidence deficiency). COR route: an independent requalification record that binds the certified closure SHA to the delta `258bbf6ab..` on the four surfaces and replays the EBH-2E/2G/2H gates against it. Owner: HARNESS-W4 owner with the independent verifier role; input needed: the certified closure SHA per surface (the producer records name `258bbf6a` as baseline, not as a certification SHA).

### EQOA-A2-049 (P6 classifier defaults directories to canonical resume): REFUTED

Evidence:
- `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py:112-124`: a path under an `A_CANONICAL_RESUME` prefix that ends with `/` and is not in `_INVENTORIED_RESTART_RESUME_PATHS` is skipped (`continue`, lines 117-122) and falls through to `G_UNCLEAR` (line 124).
- Independent call (not the producer probe): uninventoried `probe_x.py` under `intergrax/runtime/long_running/`, `intergrax/runtime/cancellation/`, `intergrax/runtime/nexus/tools/`, `intergrax/skills/`, `applications/governed_contractor_application/` returns `G_UNCLEAR`; `intergrax/runtime/execution/` and `intergrax/integrations/` return `G_UNCLEAR` through the producer probe and `test_txp6_directory_prefix_requires_inventory_for_canonical_resume` (passed).
- The older source-only `FAIL` in `eqo_closure/runs/wb07/AUD_SESSION_E.md` was written before the guard; the guard is what closes it.

Residuals (not a reversal):
- `_PREFIX_CLASSIFICATION` line 61, prefix `intergrax/contracts/execution_continuation` has no trailing slash, so the guard does not apply: any new file whose name starts with it classifies `A_CANONICAL_RESUME` without inventory (checked: `execution_continuation_probe_x.py` gives `A_CANONICAL_RESUME`). This is a file-name family of four continuation modules, not a directory.
- Non-`A` prefixes (for example `B_CANONICAL_RETRY` under `intergrax/runtime/nexus/retry/`) have no inventory guard.
- Probe defect: `ST21.a2_049` lists `intergrax/long_running/`, which is not a prefix in the classifier (the real one is `intergrax/runtime/long_running/`); that row is vacuously `G_UNCLEAR`. The other five prefixes are real.
- Discovery is marker-based (`_trace_x_p6_discovery.py:90-105`): a module with no restart/resume marker is never inventoried. The "unclassified = 0" strength of the registry was not examined.
- The adversarial-bundle test skip (`test_trace_x_p6_adversarial_bundle.py:69`, missing `TRACE_X_P6_PASS1` manifest) reproduced; the verdict does not rest on it.

### EQOA-A4-034 (dormant and duplicate retry-budget mechanisms): CONFIRMED_SCOPED

Proven (recounted by grep over `.py` in the whole run tree, including `agents/`, `applications/`, `tests/`):
- Five concrete mechanisms exist: `RetryBudget` (`intergrax/fastapi_core/execution/governance/contracts.py:41`, retries-only cap, used by `defaults.py:11,47`), `_InlineRetryBudgetLogicalCall` (`intergrax/llm_adapters/_shared/resilience.py:95`), `StepRetryBudget` (`intergrax/runtime/reliability/step_retry_budget.py:11`), `_LocalRetryBudgetLogicalCall` (`intergrax/runtime/resilience/local_provider_retry_budget.py:42`) and `LocalProviderRetryBudget` (same file, `:75`, implements `RetryBudgetPort`). They count different things (retries vs attempts) in separate vocabularies.
- Dormant in product code: `StepRetryBudget` has no reference outside its own file under `intergrax/`, `agents/` or `applications/`; only tests import it. `LocalProviderRetryBudget` and its `_Local...` helper have no product importer; the injection point `set_llm_provider_retry_budget_port` (`intergrax/llm_adapters/_shared/provider_retry_budget.py:13`) has no non-test caller, so `get_llm_provider_retry_budget_port()` is `None` by default.

Corrected: the producer says "the last 4 have 0 product references" and calls four mechanisms dormant. `_InlineRetryBudgetLogicalCall` is not dormant: `_open_retry_budget` (`resilience.py:114-120`) returns it whenever no port is set, which is the shipped default, so it is the live LLM-provider budget. Its zero count is an artefact of the probe counting only references outside its own file. Dormant in product: 3 classes in 2 mechanisms (`StepRetryBudget`; `LocalProviderRetryBudget` with `_LocalRetryBudgetLogicalCall`). Also, NPSC-5E architecture names separate step, provider and other budgets that are "not collapsed", so "duplicate" is real only where one owner sentence is missing (see blocker), not for every pair.

Not proven: any runtime fault caused by the duplication. The finding class stays an architecture risk (LOW in the handoff), a defect only in the sense of an unowned design.

Exact blocker check: the producer blocker names the missing input (owner decision: which mechanism stays, which is wired or retired) and an owner (HARNESS-W4 / PROD-Q retry-budget owner). Accepted, with a precision: the missing sentence is the one `eqo_closure/orchestration/packets/EQO-PKG-A4-034/IMPLEMENTATION_BLOCKED.md` already specifies (designate the LLM-provider owner between the inline default and `LocalProviderRetryBudget`, and say whether unwired `StepRetryBudget` stays the sanctioned step owner). COR must carry that wording; until it exists no mechanism may be deleted or wired.

### EQOA-A4-045 (artifact reference vocabularies beside DurableArtifactRef without mapping): CONFIRMED_SCOPED

Proven:
- `DurableArtifactRef` is `intergrax/contracts/artifact_ref.py:141`. The AST scan of `intergrax/` finds 19 other `*ArtifactRef*`/`*ArtifactReference*` classes (re-run: identical list).
- The producer's mapping test searches `docs/project/architecture/*.md` only (`probes.py:97`, non-recursive). The architecture document `docs/project/capabilities/architecture/ARTIFACT_LIFECYCLE.md` is outside it and names `DurableArtifactRef` together with `TraceArtifactRef`, `ReplayArtifactRef` and `ArtifactReferenceToken` (lines 25, 56, 75). Under the preregistered wording ("an architecture document names both") these 3 are mapped, so the unmapped count is 12, not 15.
- The remaining 12 have neither a `DurableArtifactRef` mention in their module nor a naming together with it in any architecture document (grep over `docs/project/capabilities`, `docs/project/architecture`, `docs/project/maintainers/architecture`): `ReliabilityDiagnosticArtifactRefs`, `ObservabilityArtifactReference`, `PersistedTraceArtifactRef`, `SharedArtifactRef`, `OptimizationArtifactReference`, `CostEvidenceArtifactRef`, `EvalEvidenceArtifactRef`, `EvidencePostureArtifactRef`, `LiveCoreProbeArtifactRef`, `TraceTimelineArtifactRef`, `SerializedArtifactRef`, `ProofArtifactRef`. Two of them are named only in documents that are findings records (campaign A baseline, `eqo_closure/runs/wb07`), not mappings.

Not proven: that any of the 12 must be replaced by `DurableArtifactRef`; several may be legitimately domain-specific. The defect is the absent stated mapping, not the coexistence.

Exact blocker check: the producer blocker names the missing input (owner decision on the single vocabulary and the mapping or retirement per class) and an owner (PDC-X D8 artifact-reference owner). Accepted. Precision for COR: the input is a mapping table for the 12 classes above; the 3 documented classes need no new input.

## 4. Drift check

Command: `git diff --stat dda5f6975 origin/development -- <probed paths>`; `origin/development` is `9279d2474`, 35 commits after the run revision.

| Scope | Drift |
|---|---|
| A2-043 surfaces: `intergrax/runtime/resilience`, `intergrax/runtime/execution`, `intergrax/llm_adapters/__init__.py`, `intergrax/memory/default_memory_control_plane.py`; the three decision-recovery test files | none |
| A2-049: `tests/qualification/trace_x`, `tests/qualification/harness_01` | none |
| A4-034: `intergrax/fastapi_core/execution/governance`, `intergrax/llm_adapters/_shared`, `intergrax/runtime/reliability`, `intergrax/contracts/retry_budget.py` | none |
| A4-045: the 19 vocabulary modules, `intergrax/runtime/nexus/artifacts`, `intergrax/runtime/evidence`, `docs/project/architecture`, `ARTIFACT_LIFECYCLE.md` | none |
| New `*RetryBudget*` or `*ArtifactRef*` classes in the diff (`intergrax agents applications tests`) | none |
| Whole product tree `intergrax agents applications` | 11 files drifted (below) |

Drifted paths (DRV list; none is in a probed path, but several fall under the classifier's `A_CANONICAL_RESUME` prefixes and the `harness_01` importer gates, so DRV must re-run):

1. `intergrax/runtime/long_running/postgresql_task_checkpoint_store.py`, `scheduler.py`, `store.py`, `uncertain_reconciler.py`, `uncertain_store_support.py`, `wiring.py`: under prefix `intergrax/runtime/long_running/`. DRV: re-run `PT21` files `test_trace_x_p6_restart_resume_directory_prefix.py` and `test_trace_x_p6_adversarial_bundle.py` and `ST21.a2_049` (inventory discovery may change; `intergrax/long_running/` in the probe must be corrected to `intergrax/runtime/long_running/`).
2. `intergrax/runtime/events/schema_guard.py`: under prefix `intergrax/runtime/events/`. DRV: same A2-049 re-run.
3. `intergrax/integrations/providers/llm_guardrail/_factory.py`: under prefix `intergrax/integrations/`. DRV: A2-049 re-run.
4. `intergrax/llm_adapters/providers/ollama_adapter.py`, `intergrax/contracts/evaluation_contracts.py`, `intergrax/runtime/architecture/golden_dataset_admission.py`: outside every probed path; DRV: re-run `tests/qualification/harness_01/test_harness_01_gates.py` (importer classification) to confirm no change.
5. `ST21` in full (it scans all of `intergrax/` for classes): re-run once to confirm the same 5 retry-budget mechanisms and 19 vocabulary classes.

A2-043 does not need a DRV re-run on code drift (zero drift on its surfaces); its COR requires the requalification record.

## 5. Corrections to the producer record (for DIS, not edited here)

1. `DISPOSITION_RECORD.md` A2-043: replace `RECORD_PRESENT_PENDING_AUD` by `CONFIRMED_RECORD_GAP`.
2. A4-034: replace "4 dormant mechanisms" by 3 dormant classes in 2 mechanisms; `_InlineRetryBudgetLogicalCall` is the live default.
3. A4-045: replace 15 by 12 unmapped classes (3 are named with `DurableArtifactRef` in `ARTIFACT_LIFECYCLE.md`).
4. Probe lessons for COR/DRV: the A4-045 doc search is non-recursive; the A2-049 prefix list holds a non-existent prefix; the A4-034 dormant count ignores intra-file use.

## 6. What this audit did not do

No product code was read beyond the cited lines; no fix was tested; no broad test run; the `TRACE_X_P6_PASS1` session was not rerun; the external push time of the amendment hash was not independently proven.
