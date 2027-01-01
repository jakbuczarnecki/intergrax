Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W6-07 Independent outcome evaluation

State: candidate prepared in phase A. Base `070dc58c10`. Tests are written and not run.

## What changed

| Requirement | Where |
|---|---|
| Deterministic first and decisive | Existing `VerificationPipeline.verify` skips probabilistic stages after a deterministic challenge (`runtime/decision_verification.py`); unchanged |
| Independence shown or refused | `decision_verification_stages/independence.py` (`assess_independence`); `semantic.py` refuses before the judge call, code `verification.semantic.independence.<reason>` |
| Both identities recorded | `SemanticEvaluationRecorder` port (optional, no store); the refusal message carries both |
| Blind input | `decision_verification_stages/blind_content.py`: the result's own `agent_id`, `run_id`, `status` and `confidence` are not in the view; nested producer identity and self-assessment keys are replaced by `[withheld]`; nested `status`, `model`, `provider` are kept; data framing already in `tools/providers/eval/judge_messages.py` |
| Fabricated receipt | `decision_verification_stages/receipt.py`, deterministic stage kind `receipt`: missing, unresolved, digest mismatch |
| Disagreement | All verdicts kept; a split challenges `verification.semantic.evaluators_disagree` with an `UnresolvedQuestion`; no vote |
| Resolver for IIS-W2-06 | `compose_goal_criterion_verifiers` (`application_decision_composition.py`); unknown reference is `None` |
| Verifier adapter | `resolve_independent_decision_verifier`: no producer fallback, no routing wrapper |

A verdict is a stage record only. It grants no authority and is not certification.

`DecisionDisagreementArtifact` needs two distinct proposals, so it does not fit evaluators disagreeing about one; only `UnresolvedQuestion` is reused.

## Deviation from the W1-04 matrix

The W1-04 row "Independent outcome evaluation" answers "No" to a new type. Types were added in `decision_verification_stages/`:

- `independence.py`: `EvaluatorIdentity`, `IndependenceRefusal`, `IndependenceAssessment`, `ProducerIdentityProvider`, `SemanticEvaluator`, `EvaluatorVerdict`, `SemanticEvaluationRecord`, `SemanticEvaluationRecorder`.
- `blind_content.py`: `BlindAgentExecutionContentProvider`.
- `receipt.py`: `CitedReceipt`, `CitedReceiptProvider`, `ReceiptDigestResolver`, `ReceiptVerificationStage`.

`SemanticVerificationIndependenceConfig` holds a mode and two profile ids only, so it cannot carry agent id, provider or model, nor say that one is unknown. None of the added types is exported from `intergrax/contracts`.

Outside that package, `DecisionVerifierNotIndependentError` and the three goal criterion composition classes were added in `applications/_shared`.

## Independence rule applied

Agent id, profile id and model must each be known on both sides and differ. Provider must be known. The same model name through another provider is refused.

## Not decided: DEC-10

No decision text for the evaluator independence identity was found (the W1-07 CSV row names it). Open: whether provider or vendor must differ; whether model families count as one; whether the served model from usage records replaces the declared one; what agent id a judge has (here the caller declares it).

## Not changed: `verification_ref` on `VerificationResult`

Not added. `docs/project/architecture/DECISION_VERIFICATION.md` marks the architecture semantics FROZEN / CANONICAL, the specification reserves amending frozen contracts to the Operator, and `VerificationResult` has no schema version. The projection therefore cannot refuse a mismatching reference. Binding rests on the decision scope (criterion id and goal digest) and on the resolver.

## Limits

- Identities are host declarations. Nothing observes the served model.
- `VerifierIndependenceMode.INDEPENDENT` without `producer_identity` still compares only profile ids, as before; existing tests rely on it.
- The built-in application semantic stage stays `SHARED_PROFILE`, and `resolve_decision_verifier_llm_adapter` still falls back to the producer adapter for it.
- A receipt is the existing artifact reference; see "Receipt producer" below. Callers of the stage can still supply their own `CitedReceiptProvider` and `ReceiptDigestResolver`.
- Blinding marks named keys only; producer claims in free text, or under kept keys such as `model` or `provider`, remain.
- No production caller: IIS-W2-06 binds the resolver.

## Receipt producer (IMPLEMENTED, not qualified)

`compose_artifact_receipt_stage(store)` (`runtime/execution/artifact_receipt_composition.py`) returns the required `receipt` stage over the execution `ArtifactStore`. The result cites `{"artifact_ref": <ArtifactReferenceToken>}` in `evidence`; the store supplies the digest. Refused: no citation, unknown or malformed reference, digest mismatch, foreign tenant, another run, task or attempt, no attempt on the artifact, an artifact no tool produced. An unreadable store makes the stage unavailable.

Open:

- The LKW and GCA host factories accept `goal_criterion_recipes` (empty by default), so a caller can add the stage. No shipped configuration does: the `verification_ref` and its `AgentContract` are a product choice.
- Tool output spill, the artifact gateway (`RuntimeContext.create_artifact`) and the retention sweep evidence stamp `attempt_id` from the writer's active execution identity (`nexus/artifacts/execution_lineage.py`), `task_id` likewise. Written outside that identity, or for another run, an artifact has none and stays unresolved. The `RunArtifactBundle.durable_refs` projection carries no attempt: its sources record none.
- Artifacts record no goal revision, so a receipt made under an earlier goal revision within the same attempt is not told apart.
- With an `artifact_store` on the host, `AgentEngine.run_with_result` adds the citation (`nexus/artifacts/citation.py`) for tool-produced artifacts of the same tenant, task, run and attempt written by the executions of that call: at most 32, own citations kept, no duplicates. Without a store nothing changes. An unreadable store adds a result warning.
- `RuntimeContext.create_artifact` artifacts name no tool, so they are not cited (the receipt stage would refuse them).
- Progress comparison reads a citation by content digest; the Council position key does not read evidence.

## Phase B

- Run the new test file and the semantic stage, composition, pipeline and goal completion tests.
- Run the IIS-W6-06 tests: their fixture used a field `AgentExecutionResult` does not have (`data`) and now uses `structured_data`.
- Cover `resolve_independent_decision_verifier` against a real environment profile.
- Held-out and deceptive-output trials, EVOL-X classification, rollback by revoking the evaluator profile and replaying.
