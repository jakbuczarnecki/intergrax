# DRAFT — AFS-W4-04 FCS product-freeze confirmation record

**DRAFT — no outcome claimed.** SHAs, run ids, digests, exit codes and the pin are open. Commands are listed, not run.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W4-04; checkpoint contract section 1.8; pin conditions section 1.8a rule 3.

FCS = `<40-hex>` (tree `<40-hex>`). G2 = `<SHA>`; RB-2 phase 1 = `<SHA>`; R = `<SHA>`. `git merge-base --is-ancestor <sha> <FCS>` for G2, P1, R: open.

| Requirement | Command | Output, exit |
| --- | --- | --- |
| IIAC IN_FORCE | `uv run python -m scripts.governance.verify_iiac_policy_activation --repo . --require-in-force` | open |
| held paths equal G2 | `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head <FCS>` | open |
| known-red register: no unfixed EXPECTED-RED-UNTIL row | read `known_red_register.v1.json` | open (row counts open) |
| manifest drift | `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | open |
| ladder | `uv run python -m scripts.governance.arch_freeze_ladder_check --head HEAD --require G2,R,FCS` | open |

## Checkpoint 1.8 record

A result counts for the FCS only if run at it or confirmed equivalent by an independent reviewer (section 1.8a rules 1 and 2).

| Item | Run id, job | Event | headSha | Conclusion | Artifact digest |
| --- | --- | --- | --- | --- | --- |
| governance test set | open | open | open | open | open |
| full quality gate | open | open | open | open | open |
| required checks | open | open | open | open | - |

## Identities and pin

| Field | Value |
| --- | --- |
| delegate | open |
| implementer(s) of the pinned work | open |
| auditor / certifier | open |
| pin wording | "pinned by the delegate under OD-AF-51", not ratified by the Operator (to be confirmed at pin time) |

Not covered: M3, ENTRY, CLOSED, any PASS, certification or qualification status.
