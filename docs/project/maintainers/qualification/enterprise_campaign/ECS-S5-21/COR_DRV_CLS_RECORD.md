# ECS-S5-21 (WB07): COR, DRV and CLS record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, instance ECS-S5-21, stages COR, DRV, CLS.
Inputs: `DISPOSITION_RECORD.md` (DIS, run revision `dda5f69752ca5635196ef65af27f6ad9818473b9`), `V_AUD_INDEPENDENT_VERIFICATION.md` (AUD, PASS_WITH_CORRECTIONS), `PREREGISTRATION.md` (not edited; hash file unchanged).
Base of this record: `origin/development` at `f97f17644f25b6f093647d09cad96201208de34c` (docs-only delta over `3dcc92246`).

## COR: corrections block (producer rows in `DISPOSITION_RECORD.md` are not rewritten)

| Finding | Producer disposition | Corrected disposition (after AUD) | Source |
|---|---|---|---|
| EQOA-A2-043 | `RECORD_PRESENT_PENDING_AUD` | `CONFIRMED_RECORD_GAP` (evidence deficiency, no regression proven); the producer label is withdrawn | AUD section 3, section 5 item 1 |
| EQOA-A2-049 | `REFUTED_AT_REV` | `REFUTED_AT_REV` (agreed) plus one residual, fixed in tests (below) | AUD section 3 |
| EQOA-A4-034 | `CONFIRMED_DEFECT` + `EXACT_BLOCKER` | `CONFIRMED_SCOPED` + `EXACT_BLOCKER`; "4 dormant mechanisms" becomes 3 dormant classes in 2 mechanisms; `_InlineRetryBudgetLogicalCall` is the live default | AUD section 5 item 2 |
| EQOA-A4-045 | `CONFIRMED_DEFECT` + `EXACT_BLOCKER` | `CONFIRMED_SCOPED` + `EXACT_BLOCKER`; 12 unmapped classes, not 15 | AUD section 5 item 3 |

### A2-049 residual: fixed (classifier defect, `tests/` only)

Defect: in `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py`, the inventory guard in `classify_restart_resume_path` applied only to prefixes ending in `/`. The prefix `intergrax/contracts/execution_continuation` (no slash) therefore classified any new file with that name start as `A_CANONICAL_RESUME` without inventory. The location is under `tests/`, so it is in scope for this stage.
Fix: one condition removed (`and prefix.endswith("/")`). An exact-match path still returns before the guard; inventoried paths still classify `A`.
Negative test: `test_txp6_filename_family_prefix_requires_inventory_for_canonical_resume` in `tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py` (new path `intergrax/contracts/execution_continuation_probe_not_in_inventory.py` must be `G_UNCLEAR`; every inventoried path of that family must stay `A_CANONICAL_RESUME`).

| Run | Command (one file, no `-n`) | Result |
|---|---|---|
| Before fix (test added, classifier unchanged) | `uv run pytest tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py -q --tb=line` | 1 failed, 1 passed (`A_CANONICAL_RESUME is G_UNCLEAR` failed) |
| After fix | same | 2 passed |

Not changed, stated: non-`A` prefixes (for example `B_CANONICAL_RETRY`) have no inventory guard, and discovery is marker-based (AUD section 3). Both are classifier-strength observations without a failing oracle.
Probe lesson: `probes.py` lists the non-existent prefix `intergrax/long_running/`. The file is covered by the preregistration hash and is not edited; the real prefix `intergrax/runtime/long_running/` is checked under DRV.

### Open corrections: exact missing input and owner (no Operator decision taken here)

| Finding | Exact missing input | Owner role | Unblocks |
|---|---|---|---|
| EQOA-A2-043 | The certified closure SHA per surface (`intergrax/runtime/resilience`, `intergrax/runtime/execution`, `intergrax/llm_adapters/__init__.py`, `intergrax/memory/default_memory_control_plane.py`). The records name `258bbf6a` as baseline, not as a certification SHA. Then an independent requalification record binding that SHA to the 27-commit delta and replaying the EBH-2E/2G/2H gates against it. | HARNESS-W4 owner, with the independent verifier role for the record | Closing the record gap |
| EQOA-A4-034 | One owner sentence (wording in `eqo_closure/orchestration/packets/EQO-PKG-A4-034/IMPLEMENTATION_BLOCKED.md`, section "Missing canonical sentence"): (a) which mechanism is the qualified LLM-provider retry owner, the inline default `_InlineRetryBudgetLogicalCall` or `LocalProviderRetryBudget` wired at the host composition root; (b) whether the unwired `StepRetryBudget` stays the sanctioned step-layer owner or is retired. Until it exists no mechanism may be deleted or wired. Only `StepRetryBudget` and `LocalProviderRetryBudget` (with its `_Local...` helper) lack a product caller. | Retry-budget owner (HARNESS-W4 / PROD-Q), reserved design decision | Any product change under `intergrax/` |
| EQOA-A4-045 | A mapping table for the 12 classes unmapped to `DurableArtifactRef`: `ReliabilityDiagnosticArtifactRefs`, `ObservabilityArtifactReference`, `PersistedTraceArtifactRef`, `SharedArtifactRef`, `OptimizationArtifactReference`, `CostEvidenceArtifactRef`, `EvalEvidenceArtifactRef`, `EvidencePostureArtifactRef`, `LiveCoreProbeArtifactRef`, `TraceTimelineArtifactRef`, `SerializedArtifactRef`, `ProofArtifactRef`. Per class: mapped to `DurableArtifactRef`, kept as a stated domain vocabulary, or retired. The audit file supplies the class list but no per-class decision; that decision is the owner's. `TraceArtifactRef`, `ReplayArtifactRef` and `ArtifactReferenceToken` are already named with `DurableArtifactRef` in `docs/project/capabilities/architecture/ARTIFACT_LIFECYCLE.md` and need no input. | PDC-X D8 artifact-reference owner | Documenting or retiring the 12 vocabularies |

## DRV: re-run at current origin/development

Revision: `f97f17644f25b6f093647d09cad96201208de34c` plus the COR test change above. One invocation per file, one pass, no `-n`. Logs: `.tmp/proof/ECS-S5-21/drv/` (session-local, not committed). `closed_world_gates` is added to the audit list because it imports the classifier changed by COR.

| Item (audit DRV list) | Command | Result |
|---|---|---|
| 1, 2, 3: `test_trace_x_p6_restart_resume_directory_prefix.py` | `pytest <file> -q --tb=line -rs` | exit 0, 2 passed |
| 1, 2, 3: `test_trace_x_p6_adversarial_bundle.py` | same | exit 0, 2 passed, 1 skipped (session manifest missing, `TRACE_X_P6_PASS1`; same skip as at the run revision, the verdict does not rest on it) |
| COR addition: `test_trace_x_p6_closed_world_gates.py` | same | exit 0, 17 passed |
| 4: `tests/qualification/harness_01/test_harness_01_gates.py` | same | exit 0, 41 passed (importer classification unchanged for the three drifted modules) |
| 5: `ST21` (`probes.py`, preregistered, unmodified) | `python probes.py <out>.json` | exit 0, head `f97f17644`: A2-043 `RECORD_FOUND` (27 post-baseline commits, 9 files; withdrawn by the AUD as a requalification record), A2-049 `REFUTED_FAIL_CLOSED`, A4-034 5 mechanisms, A4-045 19 classes with 15 unmapped under the preregistered non-recursive doc search (12 under the AUD scope) |
| Real prefix check (not preregistered) | `classify_restart_resume_path(...)` after the fix | `intergrax/runtime/long_running/__probe_not_in_inventory__.py` `G_UNCLEAR`; `execution_continuation_probe_x.py` `G_UNCLEAR`; inventoried `execution_continuation.py` stays `A_CANONICAL_RESUME` |

DRV verdict: no regression from the 11 drifted product files; static counts equal the run revision (5 and 19). Limits: the `PT21` decision-recovery files were not re-run (AUD: zero drift on their surfaces); the bundle skip persists.

## CLS: final dispositions

| Finding | Final disposition | Links |
|---|---|---|
| EQOA-A2-043 | `CONFIRMED_RECORD_GAP`; open, blocker: certified closure SHA and independent requalification record (owner: HARNESS-W4 owner with independent verifier) | `DISPOSITION_RECORD.md`; AUD section 3; COR table |
| EQOA-A2-049 | `REFUTED_AT_REV`; residual fixed in tests with a negative test (fails before, passes after) | COR section; the new test in `test_trace_x_p6_restart_resume_directory_prefix.py` |
| EQOA-A4-034 | `CONFIRMED_SCOPED`; exact blocker: owner sentence (retry-budget owner) | `EQO-PKG-A4-034/IMPLEMENTATION_BLOCKED.md`; AUD section 3 |
| EQOA-A4-045 | `CONFIRMED_SCOPED`; exact blocker: 12-class mapping table (PDC-X D8 owner) | AUD section 3; `ARTIFACT_LIFECYCLE.md` |

### Eight-stage table

| Stage | State | Artifact |
|---|---|---|
| DES | done | `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, `probes.py` |
| EXE | done | `evidence/`, `evidence_attempt1/` |
| EVD | done | `EVIDENCE.md`, `evidence/manifest.json` |
| DIS | done | `DISPOSITION_RECORD.md` |
| AUD | done | `V_AUD_INDEPENDENT_VERIFICATION.md` (PASS_WITH_CORRECTIONS, bound to `dda5f6975`) |
| COR | done for in-scope work; three corrections carry exact blockers | this file |
| DRV | done | this file |
| CLS | done | this file |

### Acceptance statement (spec criteria)

- All eight stages are recorded: yes (table above).
- The preregistration hash predates the run: yes; the AUD verified the run start 38 s after the amendment commit and noted that the push time cannot be proven from git alone (squash merge). `PREREGISTRATION.md` was not edited here.
- Every routed finding has a disposition or an exact blocker: yes. A2-049 is closed; A2-043, A4-034 and A4-045 each carry the missing input and a named owner role.
- The independent verdict is bound to the run revision: yes, `dda5f6975`.
- Negative tests exist for each corrected defect: yes. The only defect corrected here is the A2-049 residual (negative test added, fails before, passes after). No product defect was corrected: A4-034 and A4-045 are reserved owner decisions and A2-043 is an evidence gap, so no negative test is owed until a correction exists.

Acceptance of the instance is met as a record. Three findings remain open on owner input; this is not a PASS for their underlying defects. No Operator question was decided.
