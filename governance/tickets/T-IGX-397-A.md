# T-IGX-397-A | Development integration policy: guard package gate independent of GitHub required checks

Mandate: governance/mandates/M-010.yaml
Implementer session: local_531250eb-59ce-48d6-a47c-f32423a4a524

## Scope

Recorded from the Operator chat order "EXECUTION ENVIRONMENT - FINAL REMEDIATION & OPERATIONAL QUALIFICATION": prepare a
minimal consistent integration publication policy. The Operator removed all required status checks for `development` on
GitHub; `main` stays protected. The guard keeps its package gate and treats three programme-qualification checks as
informational. The Operator's merge of this PR is the decision on the policy change.

## Write set

- `governance/merge_policy/protected_paths.yaml`
- `tests/unit/governance/test_agent_merge_guard.py`
- `scripts/dev/apply_github_branch_protection.ps1`
- `scripts/governance/agent_merge.py` (module docstring only)
- `governance/rollout/BRANCH-PROTECTION-CHECKLIST.md`
- `docs/project/technical/devos/AGENT-OPERATING-LAYER.md`
- `docs/project/technical/devos/ARCHITECTURE.md`
- `docs/project/technical/devos/CI-TIER-MAP.md`
- `docs/project/technical/devos/DEVELOPER-QUALITY-PROCESS.md`
- `docs/project/technical/devos/EVIDENCE-AND-CERTIFICATION.md`
- `docs/project/technical/guides/ENTERPRISE_QUALITY_WORKFLOW.md`
- `docs/project/technical/guides/LOCAL_PUSH_GATE.md`
- `governance/tickets/T-IGX-397-A.md`

## Test contract

`uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_agent_merge_verify_git.py tests/unit/governance/test_mandate_gate.py`.
RED before the policy change: the new programme-check tests and the extended informational tuple fail.

## Acceptance

- Red or pending `arch-freeze-manifest-drift`, `enterprise-debt-register` and `ent-audit-pr-gate` do not block the guard.
- Red `held-path-freeze`, `governance-policy-pin`, `ticket-governance` and unknown checks still block.
- `required_checks` unchanged; the protection script no longer touches `development`; `main` behaviour unchanged.

## Lifecycle state

quality_gate

## Review

Independent review pending.
