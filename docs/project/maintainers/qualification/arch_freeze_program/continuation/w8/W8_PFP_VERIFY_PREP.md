# W8-01 PFP-VERIFY preparation

**DRAFT — no outcome claimed.** Refreshed and prepared before the final pin; claims no outcome. SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-01 (N11, FRZ-FRZ-10). Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

Depends (evidence): ENTRY (AFS-W7-22), post-freeze policy active (AFS-W5-07).

## Inputs

Paths below are relative to `docs/project/maintainers/qualification/` unless they start with `docs/`, `scripts/` or `tests/`; `P/` = `arch_freeze_program/`.

| Input | Source | Value |
| --- | --- | --- |
| M3 | `ARCH_FREEZE_SHA_LADDER.md`, row M3 (current value belongs to the earlier G2) | `<M3>` open |
| HEAD under check | `git rev-parse origin/development` at the time of the run | open |
| active policy | [`OD-AF-25-PFP-ACTIVATION-2026-12-16.md`](../../operator_decisions/OD-AF-25-PFP-ACTIVATION-2026-12-16.md); activation record `AFS_W5_07_PFP_ACTIVATION_RECORD.md` | recorded; still current at `<M3>`: open |
| guard matrix rows HP-1, HP-2 and references to AFS-W3G-01/02 | specification AFS-W5-07; `AFS_W5_07_PFP_ACTIVATION_RECORD.md`; `scripts/governance/verify_held_path_freeze.py`; `.github/workflows/held-path-freeze.yml` | open |
| identity allowlist | `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` (plus OD-AF-17 A for the baseline JSON) | open |
| ENTRY record | `ARCH_FREEZE_SHA_LADDER.md`; draft in [`W7_COORD_ENTRY_LADDER_DRAFT.md`](../W7_COORD_ENTRY_LADDER_DRAFT.md) section 2 | open |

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

A script form of the CHANGED-SINCE runner is recorded as run in AFS-W6-08 (`P/w6_08/RUN_RECORD.md`): `uv run python scripts/enterprise_audit/run_enterprise_audit.py --mode CHANGED-SINCE --since-sha <SHA> --output-dir <dir>`; the script inserts the `run` subcommand when it is omitted.

Not determined: the exact invocation form for the certifying record (the module form above was not executed, and no record names one form as the certifying one).
