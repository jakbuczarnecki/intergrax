# AFS-W2-08-P40: model matrix and natural alignment source freeze requalification

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

Implementer session: local_a107a227-4b62-4408-a894-686a2b04748a

## What the baselines claim

Both baselines pin sources only:

- `testing_support/decision_e2e/natural_alignment/data/source_freeze_baseline.json` (writer
  `write_natural_alignment_source_freeze_baseline`): sha256 of the bytes of the R4.R4 + R4.R5 semantic source
  groups, plus the repository HEAD at writing time.
- `testing_support/decision_e2e/model_matrix/data/source_freeze_baseline.json` (writer
  `write_model_matrix_source_freeze_baseline`): sha256 of the 15 R6 matrix modules, the frozen configuration
  (scenario, matrix version, runtime version, temperature, iterations, revision budget, analysis schema version)
  and the same HEAD field.

Neither file holds a model run, a verdict or an artifact digest. The verifiers
(`verify_natural_alignment_source_freeze`, `verify_model_matrix_source_freeze`) are Phase A preconditions: the proof
scripts `scripts/proof/ds_e2e_15j_l1_r4_r5_natural_qualification.py` and
`scripts/proof/ds_e2e_15j_l1_r6_multi_model_qualification.py` exit 2 before any live run when the freeze fails, and
`model_matrix/analysis.py` copies the status into the analysis. Re-recording therefore moves the pin to the
current sources; it does not carry any live qualification result.

Statement: no live model run (R4.R5 natural or R6 multi-model) has been re-executed for this change. Earlier live
results describe the sources of the old pins (the baseline writer commits 62b977fa6 and c413d8095) and are not
claimed for the new pins. The next live run must pass this gate first, which is its only purpose.

## Schema MISMATCH

The check named `r6 analysis schema` compares the `semantic_fingerprint` of the R6 matrix group. It is not a schema
check: the configuration block, including `analysis_schema_version`, compared MATCH and is unchanged in the
re-recorded file. The MISMATCH was only the fingerprint over the two changed blobs below. The check name is
misleading; it was left as is (renaming it would change a frozen module and the gate).

## Finding: the natural alignment baseline was stale when written

At its writer commit 62b977fa6 the baseline already held hashes of older versions for 12 of its blobs (for
example `graph_executor.py` matched version f11d4cd4e, 14 commits earlier), and mixed CRLF and LF hashing
(hash of the CRLF form of the committed blob for some files). The development checkout is LF (`i/lf w/lf`), so
four files differ from the baseline by line endings only. The re-recorded files are LF on disk and in the index.

## Dispositions

Disposition: N = behaviour-neutral for the frozen qualification (no change of the executed logic), B = behaviour
change, E = line ending only. Judged from the diff or the commit subject and size; B means the change touches
executed runtime or scenario logic and a live rerun would be needed to claim equivalence.

R6 matrix baseline (since c413d8095):

| Blob | Commit | Disposition |
|---|---|---|
| model_matrix/analysis.py | 62b977fa6 (1 line: import of completion alignment diag moved) | N |
| model_matrix/qualification_cohort_failure.py | 1ca20aa8d (`getattr(exc, "errno")` to `exc.errno`) | N |

R4.R5 baseline (since the matching version of each blob):

| Blob | Commits | Disposition |
|---|---|---|
| tracing/execution/reconciliation_phase.py | none (content equal) | E |
| tracing/execution/completion_alignment_telemetry.py | none | E |
| local_qualification_session/behavioral_coverage_evidence.py | none | E |
| local_qualification_session/contracts.py | none | E |
| tracing/execution/completion_alignment.py | 530e8b365 (PEP 604 annotations) | N |
| orchestration/graph_trace_callbacks.py | 530e8b365 | N |
| observability/qualification_runtime_trace.py | e8064d72e, e4079dfb1 (import moves), 772cb8b40 (merge, 2/1 lines), 4180ccedc, ff2948256, cfb817acb (trace bridge and schema alignment); 1de7e69ea replaces a canonical step message by the literal "evaluator loop model attempt" | B (message text), others N |
| execution/graph_executor.py | 09cba1adb (PR 1781: typed posture read via declared_production_mode), 42cbe7e1a, 805c33854, 7431cfe58, a918c6588, 716ed746f, a452de39a (relocation, resume, checkpoint, policy read); 23e3efdb0 (140/173 lint rewrite); 8d4b5b37f, 6ea648946, 933af5845, a546763ac, abe5e85af (routing and production posture); 79279df90, ae162f9bf (KR-13 decision rewire) | B (all but 42cbe7e1a import path and 23e3efdb0 lint, which are unknown without a rerun) |
| orchestration/graph_runner.py | c90c3edcf, 3a343ca48, 67e5c1486, a918c6588, 2fbd21617 (789/817 drain protocol), b76a0c3b0, 79279df90, ae162f9bf | B |
| platform_proofs/.../scenario.py | 79279df90 (118/62), 7bc01be47 | B |
| platform_proofs/.../investigator_agent.py | 864fe6adb (adds Agent.run to the fixture agent), 7368963bd (type annotation) | B (864fe6adb), N (7368963bd) |
| testing_support/.../completion_alignment_producer_reachability.py | 79279df90 (reader fix for typed persisted events) | B (proof reader) |
| controlled_alignment/runner.py, evidence.py | 7bc01be47 (typed persisted events read, formatting) | B (proof reader) |

Every change is a merged development change; none is an unreviewed local edit. The pin is requalified to the
current sources, with the live-run statement above.

## Re-recorded values after PR 1781

PR 1781 (development 09cba1adb) changed `intergrax/runtime/nexus/execution/graph_executor.py` in four lines: the
retry posture read `getattr(self._retry_engine, "production_mode", None)` became the typed
`declared_production_mode(self._retry_engine)`. The fail-closed refusal of an unset UAEP context assembly in strict
posture lives in other files of that PR, not in this blob. Disposition of the graph_executor.py change: behaviour
change in principle (typed read replaces a dynamic one; the value read is the same declared attribute, but strict
refusal semantics now apply through the typed contract), so it is listed as B and not claimed as neutral.

Final values, merged with development 09cba1adb (checked after the merge; only this one blob drifted between
86848accb and 09cba1adb):

- `natural_alignment/data/source_freeze_baseline.json`: `graph_executor.py` content_hash
  `2bd7773d264eac1bf1e09c7de75a3582691a20638871db4441d343b0ca66ad46`, re-recorded with the repository writer
  (LF kept; `semantic_fingerprint` and `repository_head_sha` updated by the writer).
- `controlled_alignment/data/source_freeze_baseline.json`: already re-recorded by PR 1781 with the same hash
  `2bd7773d...`; left unchanged.
- `model_matrix/data/source_freeze_baseline.json`: no change (R6 groups do not contain that file).
