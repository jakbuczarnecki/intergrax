# W8-01 PFP-VERIFY

**DRAFT - PREPARED BEFORE ENTRY - NOT EVIDENCE**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-01 (N11, FRZ-FRZ-10).

Nothing in W8 has been run. `AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`; `Q/` = `docs/project/maintainers/qualification/`.

## Acceptance text (specification)

- Goal: "the post-freeze policy is active and verified (CHANGED-SINCE M3)."
- Results: verification record. Acceptance: "policy active; changes since M3 only within allowlist." Evidence class: V-RUN (C-RUN: clean checkout, actual tested SHA, full command lines, exit codes, artifact digests).

## Before the run

**The Operator is told before this run starts.** It is a real audit run, not a document step. It can escalate itself to the FULL check set (see below), which may be long.

Precondition: ENTRY recorded (`<ENTRY record>`). No run id or result exists.

## Command

```text
uv run python -m scripts.enterprise_audit.run_enterprise_audit --mode CHANGED-SINCE --since-sha af686cd497310f2133eae49caac86428a2a77546
```

The script inserts the `run` subcommand when it is omitted. Without `--output-dir` the report goes to `.tmp/proof/ent-audit-x/cli-run`. No `--check-id` and no `--non-certifying` for the certifying record.

## Inputs

| Input | Value or source |
| --- | --- |
| M3 | `af686cd497310f2133eae49caac86428a2a77546` (`Q/ARCH_FREEZE_SHA_LADDER.md`, row M3) |
| HEAD under check | `<HEAD40>` (clean checkout of `origin/development` at the time of the run) |
| Audit manifest and impact map | as committed at `<HEAD40>`; M3 must be an ancestor of HEAD |
| Active policy | OD-AF-25 (`AFP/operator_decisions/OD-AF-25-PFP-ACTIVATION-2026-12-16.md`); `Q/AFS_W5_07_PFP_ACTIVATION_RECORD.md` |
| Guard | `scripts/governance/verify_held_path_freeze.py`; `.github/workflows/held-path-freeze.yml`; `AFP/held_path_freeze.v1.json` |
| Identity allowlist | `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` |

## Expected outputs

| Output | Content |
| --- | --- |
| `enterprise_audit_report.json`, `enterprise_audit_report.md`, `enterprise_audit_outcomes.json` | in the output directory |
| stderr `NOTICE:` lines | selection reasons, including an escalation to FULL |
| exit code | 0 CLEAN, 1 VIOLATION, 2 INCOMPLETE, 3 INTERNAL |

Selection rules read in `intergrax/platform/enterprise_audit/changed_since.py`: a changed product path mapped to no check escalates to FULL; an unmapped fail-closed non-product path ends the run before any check (exit 3). Which applies to `M3..<HEAD40>` is not determined.

## Companion checks

```text
uv run python -c "from tests.qualification.ebh_7._ebh7_f10_canonical_inputs import executable_identity_violations as v; print(v('af686cd497310f2133eae49caac86428a2a77546', '<HEAD40>'))"
git diff --name-status af686cd497310f2133eae49caac86428a2a77546 <HEAD40>
```

## Known issue for "changes since M3 only within the allowlist"

Read by `git diff` at `cbd34f703b` (not a validator run): seven documentation paths outside `docs/project/maintainers/qualification/` differ from M3 (DF-296). OD-AF-113 point 1 accepts them **at ENTRY** as a declared, explained difference and moves the allowlist correction **after CLOSED** (DF-301). No record read extends that to AFS-W8-01, N2 or the W8 closure chain, whose text requires `executable_identity_violations(M3, HEAD)` empty. This needs a resolution before the record can state the acceptance.

## Record (empty)

| Item | Result |
| --- | --- |
| policy active | `<result>` |
| changes since M3 only within the allowlist | `<result>` |
| command, HEAD, run id, exit code, artifact digests | `<values>` |
