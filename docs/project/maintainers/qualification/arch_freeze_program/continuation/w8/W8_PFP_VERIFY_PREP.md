# W8-01 PFP-VERIFY preparation

**DRAFT — no outcome claimed.** SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-01 (N11, FRZ-FRZ-10). Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

Depends (evidence): ENTRY (AFS-W7-22), post-freeze policy active (AFS-W5-07).

## Inputs

| Input | Source | Value |
| --- | --- | --- |
| M3 | ladder | open |
| HEAD under check | `development` | open |
| active policy | OD-AF-25 (PFP-ACTIVATE), record [`OD-AF-25-PFP-ACTIVATION-2026-12-16.md`](../../operator_decisions/OD-AF-25-PFP-ACTIVATION-2026-12-16.md) | recorded; still current at M3: open |
| guard matrix rows HP-1, HP-2 and references to AFS-W3G-01/02 | spec AFS-W5-07 | open |
| identity allowlist | `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` (plus OD-AF-17 A for the baseline JSON) | open |
| ENTRY record | ladder | open |

## Commands (not run)

```text
uv run python -m scripts.enterprise_audit.run_enterprise_audit --mode CHANGED-SINCE --since-sha <M3>
uv run python -c "from tests.qualification.ebh_7._ebh7_f10_canonical_inputs import executable_identity_violations as v; print(v('<M3>', '<HEAD>'))"
git diff --name-status <M3> <HEAD>
```

## Record

| Item | Result |
| --- | --- |
| policy active | open |
| changes since M3 only within the allowlist | open |
| run id, exit code, artifact | open |

Not determined: the exact invocation form of the CHANGED-SINCE runner for the certifying record (module form above read from the script's arguments, not executed).
