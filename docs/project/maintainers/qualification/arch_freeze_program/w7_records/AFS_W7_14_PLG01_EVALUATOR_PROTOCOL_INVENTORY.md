# AFS-W7-14 PLG-01: `*Evaluator` Protocol inventory (D-class record)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md
Required by: OD-AF-28 R18 (`operator_decisions/OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md`, line 98). Pin: M3''' aabbddf4 (product code unchanged on development since).

## Ruling text (R18)

"A (recommended): `eval.Evaluator` is the sole D5-R005 contract. The other 24 are domain policy/decision ports owned by their domains, outside D5. Record an inventory (25 Protocols, owner domain each) as the evidence, keep the EX-D5-01 wording (groundedness not claimed)."

## Method

`rg -n --glob '*.py' 'class \w*Evaluator\w*\(.*Protocol' intergrax agents applications`, plus a multi-line variant (`class X(` then `Protocol` on the next line): 0 further matches. Owner domain is the top-level package or sub-package that holds the file.

## Inventory: 25 Protocols in `intergrax/`

| # | Protocol | file:line | Owner domain |
|---|---|---|---|
| 1 | `WorkerGoalEvaluator` | `intergrax/autonomous_work/goal_evaluation_ports.py:79` | autonomous_work |
| 2 | `CapabilityGovernanceEvaluator` | `intergrax/capability_catalog/governance.py:50` | capability_catalog |
| 3 | `ControlPlaneMutationPolicyEvaluator` | `intergrax/contracts/control_plane_mutation.py:334` | contracts (control-plane mutation) |
| 4 | `DecisionAuthorizationEvaluator` | `intergrax/contracts/decision_authorization.py:469` | contracts (decision authorization) |
| 5 | `DecisionRevisionPolicyEvaluator` | `intergrax/contracts/decision_revision.py:260` | contracts (decision revision) |
| 6 | `EvidenceEvaluatorStrategy` | `intergrax/contracts/enterprise_reliability/plugin_spi.py:254` | contracts (enterprise reliability) |
| 7 | `ExecutionCapacityEvaluator` | `intergrax/contracts/execution_capacity/admission_decision.py:45` | contracts (execution capacity) |
| 8 | `MeaningfulSideEffectPolicyEvaluator` | `intergrax/contracts/meaningful_side_effect_policy.py:51` | contracts (meaningful side effect) |
| 9 | `MultiAgentCoordinationGovernanceEvaluator` | `intergrax/contracts/multi_agent_coordination_governance.py:261` | contracts (multi-agent coordination) |
| 10 | `PhysicalDelegationGovernanceEvaluator` | `intergrax/contracts/physical_delegation_governance.py:239` | contracts (physical delegation) |
| 11 | `RuleBasedEvaluator (generic)` | `intergrax/contracts/rule_based_strategy.py:44` | contracts (rule-based strategy) |
| 12 | `SelfHealingConfidenceEvaluatorRegistry` | `intergrax/contracts/self_healing/adaptive/registry.py:51` | contracts/self_healing (adaptive) |
| 13 | `SelfHealingConfidenceEvaluator` | `intergrax/contracts/self_healing/adaptive/spi.py:28` | contracts/self_healing (adaptive) |
| 14 | `HumanApprovalEvaluator` | `intergrax/contracts/self_healing/autonomy/approval_evaluation.py:50` | contracts/self_healing (autonomy) |
| 15 | `AutonomyDecisionEvaluator` | `intergrax/contracts/self_healing/autonomy/decision_evaluator.py:15` | contracts/self_healing (autonomy) |
| 16 | `AutonomyPolicyEvaluator` | `intergrax/contracts/self_healing/autonomy/policy_evaluation.py:45` | contracts/self_healing (autonomy) |
| 17 | `AutonomyRiskEvaluator` | `intergrax/contracts/self_healing/autonomy/risk.py:71` | contracts/self_healing (autonomy) |
| 18 | `StrategyQualityEvaluator` | `intergrax/contracts/self_healing/quality_evaluation/evaluator.py:16` | contracts/self_healing (quality evaluation) |
| 19 | `TrajectoryEvaluator` | `intergrax/contracts/trajectory_verification.py:45` | contracts (trajectory verification) |
| 20 | `Evaluator` | `intergrax/eval/evaluators.py:45` | eval (D5) |
| 21 | `ExternalContractCompatibilityEvaluator` | `intergrax/integrations/contracts/external_contract_compatibility.py:536` | integrations |
| 22 | `RoutingEvaluator` | `intergrax/llm_adapters/contracts/routing_evaluator.py:17` | llm_adapters (routing) |
| 23 | `MultiAgentCoordinationPolicyEvaluatorPort` | `intergrax/runtime/governance/multi_agent_coordination_governance.py:36` | runtime/governance |
| 24 | `PhysicalDelegationPolicyEvaluatorPort` | `intergrax/runtime/governance/physical_delegation_governance.py:22` | runtime/governance |
| 25 | `MeaningfulSideEffectEvaluator` | `intergrax/runtime/policy/meaningful_side_effect.py:19` | runtime/policy |

Count: 25 (1 contract `eval.Evaluator`, 24 domain ports). `agents/` and `applications/` contain no `*Evaluator(Protocol)` in product code. One test-only duplicate name exists outside the 25: `agents/external_contractor_adapter/tests/fakes/external_work_authorization_boundary.py:63` `MeaningfulSideEffectPolicyEvaluator(Protocol)` (test fake, not counted). Out of scope (test support, not product): three `*Evaluator(Protocol)` in `testing_support/`: `decision_e2e/model_matrix/governance_controlled_model_routing/protocol.py:25` `PolicyEvaluator`, `decision_e2e/model_matrix/self_improvement_governance/protocol.py:29` `SelfImprovementPolicyEvaluator` and `:43` `EvolutionRiskEvaluator`.

## Sole D5-R005 contract

`eval.Evaluator` (`intergrax/eval/evaluators.py:45`) is the sole D5-R005 contract. The other 24 rows are policy/decision ports owned by the domains named above and lie outside D5.

## EX-D5-01 wording (kept)

EX-D5-01: groundedness NOT_CLAIMED; D5-R005 reworded by PT-D07 (RW_PLAN_v21.md line 919; MEP-AF2_v2.1.md line 307; eder_triage/EDER_EXAMINATION_AFS_W2_03_P8.md line 77: no shipped judge, `judge.groundedness` only in `d5/test_d5_evaluators.py`). This record does not change that wording.

## Evidence P4b at aabbddf4

`tests/qualification/pdc_x/d5` `test_d5_evaluators` r005 nodes: 12 passed, 0 failures. Local operator evidence file: `.tmp/proof/w7-05/m3ppp-evidence/P4b.xml` (local, not committed).

## Drift check

`uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .`: "OK: the final manifests of G2 aabbddf4e70cf9c4dc0e5526359434069af06b2d match the HEAD tree".

No row verdict is given here.
