# AFS-W7-05 phase B run manifest

Item AFS-W7-05-P236, 2026-12-25. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` at `origin/development` `1933c8794e9d55e8439fe81ad98f80205fb0630c`, sections 1.8, 1.8a rule 1 and 1.8b B. Companion of the [run index](./AFS_W7_05_M3_RUN_INDEX.md), section 11.

This manifest is preparation. Nothing was run to write it. It claims no result beyond the runs it cites with their own SHA.

## Common inputs

- Input tree: the integrated phase B candidate. Its SHA is **not determined** (the branch still receives work). Static base of this manifest: `afs-final-repair-package-2` at `0acf45a0dd2b5463cde888f00a8f318235df892c`, tree `ab59977f10a0e9ff28a93758813b3ae54c715825`.
- Environment, CI: GitHub runner and service containers as `.github/workflows/unit-tests.yml` (or the named workflow) declares them at the candidate tree; dependencies from `uv.lock` of that tree.
- Environment, local: the original Windows environment, `uv run`, Python 3.12, no xdist, no Docker.
- `ci-run` below is the `ci-run` subcommand of the governance CLI (`scripts.governance.igx_gov`), with `--profile <name> --sha S --ref R`; R is `development` or a branch whose remote head is S.
- Reuse (1.8a rule 2): a prior run is reused only if its relevant inputs are identical or an independent reviewer records the equivalence. Product paths differ between `4b391807e5` and `0acf45a0dd` (`intergrax` 8 files, `platform_proofs` 3, `scripts` 2, `tests` 6); none differ between `1ff543331f` and `0acf45a0dd`. The branch `afs-w7-05-p235-hosts-imports` (`8d58ed04c7`) changes product paths again.

## Scopes

### B1. Full quality gate (`ci full`)

| Field | Value |
| --- | --- |
| Consumers | AFS-W2-08, AFS-G2-01, AFS-W4-04, AFS-W6-01, AFS-W6-07, AFS-W6-11, AFS-W7-02 |
| Command | `ci-run`, profile `full` |
| Input tree | candidate S |
| Environment | CI |
| Reusable prior run | run 51765087959 at `4b391807e539938e657ce26c9d7db6d03ec3a296`, success; skipped jobs include `governance-fast`, `pt-b01`, `pt-b02`, `pt-v03`, `evol-x-b4-preflight`, `ebh7-p03-l3`. Not input-equivalent to the tip. |

### B2. `governance-fast` with JUnit artifact

| Field | Value |
| --- | --- |
| Consumers | AFS-G2-01 and the other checkpoint consumers of section 1.8 |
| Command | Regression gate `push` job `governance-fast` (no separate dispatch when the push run exists) |
| Input tree | candidate; a real `development` SHA where the check needs one |
| Environment | CI |
| Reusable prior run | push run 51694359741 at `e7d7c26ae38af0bfecbbb71fc3e5db3a3cc26f8c`, success (earlier candidate). Pull request run 51801148320 at `0acf45a0dd`, success; whether it carries the JUnit artifact: not determined. |

### B3. Pull request guard workflows

| Field | Value |
| --- | --- |
| Consumers | required checks of the publication guard, AFS-G2-01, AFS-W3G-05, AFS-W5-08 |
| Command | run by the pull request of the integrated candidate (no manual dispatch) |
| Input tree | pull request head |
| Environment | CI |
| Reusable prior runs | at `0acf45a0dd`, all success: boundary-gates 51801148388, arch-freeze-manifest-drift 51801148352, held-path-freeze 51801148324, enterprise-debt-register 51801148464, ENT-AUDIT pull request 51801148355, LLM adapters guard 51801148318, RAG guard 51801148322. Reused only for an unchanged head. |

### B4. PT-B01

| Field | Value |
| --- | --- |
| Consumers | AFS-W2-08, AFS-G2-01, AFS-W6-01 |
| Command | `ci-run`, profile `pt_b01` |
| Input tree / environment | candidate / CI |
| Reusable prior run | 50854163421 (at M3 `026479a835588a281517cf302e390e6770b725bc`), not input-equivalent. Run 51681767544 at `67d5041ee` was red. |

### B5. PT-B02

| Field | Value |
| --- | --- |
| Consumers | AFS-W2-08, AFS-G2-01, AFS-W6-01 |
| Command | `ci-run`, profile `pt_b02` |
| Input tree / environment | candidate / CI |
| Reusable prior run | 50854169213 at `026479a835`; input equivalence not established. |

### B6. PT-V03

| Field | Value |
| --- | --- |
| Consumers | AFS-W2-08 and the checkpoint consumers |
| Command | `ci-run`, profile `pt_v03` (whole directories `tests/qualification/harness_01` and `tests/qualification/ebh_5`) |
| Input tree / environment | candidate / CI |
| Reusable prior run | 50854175555 at `026479a835`; input equivalence not established. |

### B7. EBH-7 L3

| Field | Value |
| --- | --- |
| Consumers | EBH-7 pin re-record, AFS-W6-11 |
| Command | `ci-run`, profile `ebh7_p3_l3` |
| Input tree / environment | the final tree, after the last tree change (OD-AF-68 decision 3) / CI |
| Reusable prior run | none cited for the candidate tree. Approval recorded, no result claimed. |

### B8. EVOL-X B4 preflight

| Field | Value |
| --- | --- |
| Consumers | AFS-G2-01, EVOL-X closure |
| Command | `tests/unit/qualification/test_evol_x_closure_preflight_b4.py` (CI job `evol-x-b4-preflight`; local run in separate processes as recorded in the readiness record) |
| Input tree / environment | candidate (binds `scripts/governance`) / CI or local |
| Reusable prior run | local at `ac333eac83a428f0db1f986fe63234cfb826320f`: 506 passed, 2 skipped; job success in push run 51694359741. Input equivalence not established (`scripts` changed). |

### B9. Closed-world strict certification

| Field | Value |
| --- | --- |
| Consumers | AFS-G2-01 |
| Command | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/<id>/<run>/b1` |
| Input tree / environment | candidate / local |
| Reusable prior run | at `ac333eac83`: exit 0, `strict_pass=true`; not reused on a changed tree. No run id (local). |

### B10. Pre-G2 phase check

| Field | Value |
| --- | --- |
| Consumers | AFS-G2-01, AFS-W3-24 |
| Command | `uv run python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` |
| Input tree / environment | candidate / local |
| Reusable prior run | at `ac333eac83`: exit 0 (39/39 ownership and negative tests). No run id (local). |

### B11. PT-G01 gates

| Field | Value |
| --- | --- |
| Consumers | AFS-G2-01 |
| Command | covered by shard `governance-quality` of B1; the ten files of `AFS_W3G_09_PT_G01_GATE_SET_RECORD.md` run alone only if B1 does not cover them |
| Input tree / environment | candidate / CI |
| Reusable prior run | run 51457388850 (`ci full` at `ac333eac83`), success; superseded as input by B1. |

### B12. Twelve known red nodes

| Field | Value |
| --- | --- |
| Consumers | AFS-G2-01 (expected-red condition), AFS-W6-02, AFS-W6-11 |
| Command | `uv run pytest` over `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py` (7 nodes), `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py` (3), `tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py` (2) |
| Input tree / environment | candidate / local or B1 |
| Reusable prior run | none cited. Counts are those of the closure worklist; node ids not re-derived here. A red node stays red (no tolerance without an Operator decision). |

### B13. Tests written and not run

| Field | Value |
| --- | --- |
| Consumers | AFS-W7-05 (DF-222, DF-221 and DF-231 repairs), FRZ-DEBT-03, AFS-G2-01 |
| Command | `uv run pytest tests/unit/applications/test_afs_w7_05_p192_host_human_decision_store.py tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py`, and the node `test_run_serializes_a_returned_document` |
| Input tree / environment | candidate including `8d58ed04c7` / local; whether the shards of B1 select them: not determined |
| Reusable prior run | none. |

### B14. M3 certification suites, ENT-AUDIT FULL and FREEZE

| Field | Value |
| --- | --- |
| Consumers | AFS-W6-01 to AFS-W6-13, AFS-W7-02, AFS-W7-05 to AFS-W7-21 |
| Command | per scope as sections 3, 4, 8 and 9 of the run index; ENT-AUDIT FULL and FREEZE by workflow |
| Input tree / environment | actual M3 (phase C) or an equivalent candidate / local and CI |
| Reusable prior run | run index sections 3 to 9 at `026479a835` (12095 passed, 25 failed, 8 errors, 129 skipped); FULL 50854181566; FREEZE 50854187977 and 50868502521. Rows whose inputs changed since are owed again; the per-family input map is a separate preparation item. |

### B15. Independent audits (not test runs)

| Scope | Consumers | Input | Reusable prior evidence |
| --- | --- | --- | --- |
| PT-Q02 | AFS-W4-01 | range `a73d15ab3..` candidate | `audits/PT_Q02_W4_01_AUDIT_a73d15ab3_f8085e40f.md`, bound to the earlier G2 `f8085e40` |
| RB-2 certifier round | AFS-W4-02 | final G2 | round g8, bound to `4b391807e5` |
| ECAP-2C | AFS-W7-03 | actual M3 | `AFS_W7_03_ECAP_2C_VERDICT_RECORD.md` (earlier M3) |
| PT-VBN | AFS-W7-04 | actual M3 | `AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md` (earlier M3) |
| B6 and family row verdicts | AFS-W7-02, AFS-W7-05 to W7-21 | actual M3 | `AFS_W7_02_B6_M3_VERDICT_RECORD.md` and the row records (earlier M3s) |
| Review of the OD-AF-68 residue (review finding 7) | reviewer of the integrated candidate | `f8085e40f4..4b391807e5` | [hunk classification](../operator_decisions/OD-AF-68-APPENDIX-RESIDUE-HUNK-CLASSIFICATION-2026-12-25.md) (input, not a review) |
| W8-INDEP-CONFIRM | W8 | phase D | none |

## Not determined

- The candidate SHA.
- Which local scopes B1 already covers beyond PT-G01.
- The output of the five red tests outside the ledger (diagnosed in phase B from existing output).
- A reusable run of `evol_x_p3_l3` or `diagnostics_full`, and whether either is required.
