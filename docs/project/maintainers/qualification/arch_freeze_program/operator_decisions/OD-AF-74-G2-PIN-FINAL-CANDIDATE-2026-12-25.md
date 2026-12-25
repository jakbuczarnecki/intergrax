# DECISION - OD-AF-74 (AFS-W7-05) delegate's final G2 pin record

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-74-G2-PIN-FINAL-CANDIDATE-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | Specification sections 1.8a rule 3, 1.8b phase C and [OD-AF-51](./OD-AF-51-CLOSURE-CONTRACT-CORRECTION-2026-12-23.md) (delegated pin). |
| **Date** | 2026-12-25 |
| **Written by** | goal item AFS-W7-05-P243, on the delegate's instruction |

## Status

G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e` (tree `895bfb5020d92a8e2c7980a1fb78819ed95e0a55`), **pinned by the delegate under OD-AF-51** (section 1.8a rule 3). Not ratified by the Operator; no Operator statement names this SHA. It takes effect only when the carrying pull request (PR 2317) is merged as a merge commit. It is void if a held path changes before that. This record declares no PASS of G2, of the checkpoint, of any FRZ row or of any qualification status.

It is the one final G2 of this publication. It supersedes the provisional implementation-phase pin `1ff543331f34402cf596a6374491bc7dd8adb8fc` ([OD-AF-71](./OD-AF-71-G2-PROVISIONAL-PIN-IMPLEMENTATION-PHASE-2026-12-25.md)), and through it `4b391807e539938e657ce26c9d7db6d03ec3a296`. It is the last commit that changes a held path: no held path differs between it and `96e72d1696ddc176a0d6db5f3a6becaa86d103af`, the head the checks below ran on.

## Identities

- Delegate: campaign orchestrator session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`.
- Writer of this record and runner of the commands: the agent of goal item AFS-W7-05-P243. **It is not independent of the package:** the same agent made earlier changes of this pull request, including the held change of `7587937793` (AFS-W7-05-P240) and the replay ledger and gate changes under `tests/`.
- Producers of the package: the implementers of the AFS-W7-05 items carried by PR 2317.
- Independent auditor or certifier of this pin: **none yet**. No row auditor has read the held delta listed below. OD-AF-51 point 5 keeps that obligation; it is open.

## Commands

| Command | Exit | Result |
| --- | --- | --- |
| `uv run --frozen python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` | 0 | `PRE_G2_OP_B_SETTLEMENT=PASS`, `PLAN_STRUCTURE=PASS`, `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`; no independent plan audit |
| `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/p243/b1` | 0 | `ok=true`, `strict_pass=true`, `execution_sha=96e72d1696ddc176a0d6db5f3a6becaa86d103af` (held paths identical to G2), not G2 itself |
| `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py generate --root <detached checkout of G2> --out <manifests folder>` | 0 | only the provenance lines changed; `FINAL_INDEX.json` re-hashed (LF) |
| `uv run python scripts/gates/check_not_composed_reachability.py --closed-world` | 0 | 8 capabilities, 20 declared entry symbols |
| `git merge-base --is-ancestor` of `4b391807e5`, `1ff543331f` and `origin/development` (`1933c8794e`) against G2 | 0, 0, 0 | previous pins and the current development head are ancestors |

The held-path freeze check and the manifest drift check run on the commit that carries this record; their output is in the description of PR 2317.

## CI runs

No CI run has G2 itself as its candidate. The runs below have `2faaf6edf6e52eabdb9a2ca8eaf69eb72cec75b4`, which contains G2; the commits between them change no held path. The equivalence required by section 1.8a rule 2 has **not** been confirmed by an independent reviewer, so no result is claimed for G2.

| Run | Name | Conclusion |
| --- | --- | --- |
| 51830315458 | `ci full @ 2faaf6edf6` | success |
| 51830330728 | `ci pt_b02 @ 2faaf6edf6` | success |
| 51832108288 | `ci pt_v03 @ 2faaf6edf6` | success |
| 51830323264 | `ci pt_b01 @ 2faaf6edf6` | **failure** (replay closure counter; repaired under `tests/` in `96e72d1696`) |
| 51830249584, 51830249605 | Regression gate, boundary-gates (`pull_request`) | success |
| 51835542491 | `ci pt_b01 @ 96e72d1696` | in progress when this record was written; no result claimed |

## Held delta since the previous pin

`git diff --name-only 1ff543331f34402cf596a6374491bc7dd8adb8fc 75879377930b61c29c420ae3ab7aad2db47abc4e -- intergrax agents applications scripts .github pyproject.toml uv.lock` names 14 paths, from `8d58ed04c7`, `6d2d9a0893`, `e119afb925` and `7587937793`. No Operator acceptance covers them, nor the delta from `4b391807e5` to `1ff543331f`; OD-AF-68 and its appendix stop at `4b391807e5`.

- `applications/attestation_demo/host/factory.py`
- `applications/intergrax_assistant_application/host/factory.py`
- `applications/poc_template_application/host/factory.py`
- `intergrax/integrations/_shared/p2/clients.py`
- `intergrax/integrations/_shared/p2/factories.py`
- `intergrax/integrations/_shared/p5/factories.py`
- `intergrax/integrations/contracts/issue_tracker.py`
- `intergrax/integrations/providers/issue_tracker/gitlab/adapter.py`
- `intergrax/integrations/providers/issue_tracker/gitlab/client.py`
- `intergrax/integrations/providers/issue_tracker/jira/adapter.py`
- `intergrax/integrations/providers/issue_tracker/jira/client.py`
- `intergrax/scaffold/new_application.py`
- `intergrax/tools/providers/issues/contracts.py`
- `intergrax/tools/providers/jira/contracts.py`

## Open, not decided and not signed here

- Operator ratification of this G2.
- OD-AF-12 and IIAC activation (RB-2) for this G2, and the R re-bind; the recorded activation belongs to an earlier G2.
- RESIDUAL acceptances.
- AFS-G2-01 acceptance and the checkpoint, including the development-stage `governance-fast` run after the merge.
- The replay gate rule change of AFS-W7-05-P242 (orchestrator decision, not an Operator ratification).
- FCS, M3, `TEST_EXECUTION_SHA` rebind (EBH-7 identity and F10 matrix, DF-029 and DF-044, stay red until then), ENTRY, CLOSED.
