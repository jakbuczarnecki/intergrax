# FINAL CERTIFICATION RUNBOOK (g9): from here to R

**DRAFT — PENDING VERIFICATION; no certification run, no activation**

G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (1.8, 1.8a, 1.8b, AFS-G2-01, AFS-W4-01..03).

Start condition ([OD-AF-98](../operator_decisions/OD-AF-98-NO-HEAVY-CI-UNTIL-ROADMAP-END-2026-12-27.md)): the whole roadmap is carried out. Full certification and full tests run **once**. No heavy run or CI dispatch before that.

Stop rule: if a change outside `docs/` is needed after this G2, the pin moves (1.8a rule 4); re-derive `audit_scope.json` and `test_matrix.txt` and refresh only the invalidated evidence.

| # | Step | Command or act | Who | Weight |
|---|---|---|---|---|
| 1 | Confirm the pin still holds | `uv run python scripts/governance/verify_held_path_freeze.py --repo-root . --head HEAD`; `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .`; `git diff --name-only 4d605cc0ce7ed1a469ee4b9a42441a91e411d999 origin/development` shows `docs/` only (I-3) | orchestrator | light |
| 2 | Choose the run SHA `S`: `development` head with held paths equal to G2; collect the existing run inventory first | `git rev-parse origin/development` | orchestrator | light |
| 3 | The one full CI run | `uv run python -m scripts.governance.igx_gov ci-run --profile full --sha <S> --ref development` | orchestrator; dispatch within the Operator's consent rule in force | heavy (CI) |
| 4 | `pt_b01`, `pt_b02`, `pt_v03`, only where step 3 does not already cover the obligation | same command with `--profile pt_b01`, `pt_b02`, `pt_v03` and `--sha <S>` | orchestrator | heavy (CI) |
| 5 | Governance evidence | Regression gate push `governance-fast` job at `S` with its JUnit artifact | CI | read only |
| 6 | PT-B rows outside the CI profiles, PT-V04, R04, R24, R25 | manifest commands as in `AFS_G2_01_PT_B_ROWS_RESULTS_2026-12-26.md`; R04, R24, R25 need the overlay probes and the `llm-langchain-ollama` extra. A row not run needs an Operator disposition for this G2; OD-AF-76 covers the previous G2 only | qualification runner; Operator for dispositions | heavy |
| 7 | Replay-X rows PENDING VERIFICATION (56) and the replay-gate rows | run or show equivalence per row | qualification runner plus independent reviewer | heavy |
| 8 | Expected-red set and probe | read `known_red_register.v1.json` (no EXPECTED-RED-UNTIL row without FIXED); run the probe of AFS-G2-01 or obtain an Operator waiver for this G2 | runner; Operator for a waiver | heavy if probed |
| 9 | Row audit of the held delta (OD-AF-51 point 5) | independent reading of the 55 held files | independent row auditor | light |
| 10 | PT-Q02 (AFS-W4-01) | complete `PT_Q02_W4_01_REPORT_DRAFT_G9_4d605cc0.md`, file it under `arch_freeze_program/audits/`, add the register row | independent auditor, distinct from AFS-W7-03, W7-04 and W8-03 | light |
| 11 | RB-2 Session B replay at G2 | the single command in `iiac_evidence/ARCH-FREEZE/RB-2/g9/test_matrix.txt`; complete dossier, findings JSON, handoff record | Session B auditor; Operator-mode flag set by the Operator | heavy |
| 12 | Certification | certifier record; create `iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G9.json`; `uv run python scripts/governance/verify_iiac_audit_manifest.py <M> --require-handoff-template --repo .` and `uv run python scripts/governance/verify_iiac_role_separation.py <M> --strict-product-diff --repo .` | certifier (new session) | light |
| 13 | Ratification of the G2 pin OD-AF-99, if the Operator chooses to | Operator statement naming the SHA | Operator | act |
| 14 | OD-AF-12 activation for this G2 (P1 authority) | the statement in `IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_DRAFT.md`, given after steps 11 and 12 | Operator | act |
| 15 | P1: OD file plus `IIAC_POLICY_ACTIVATION_RECORD.json` for the new G2 | as in commit `70e2f27fbc` | activation delegate (not certifier, not implementer) | light |
| 16 | P2 = R: bind `effective_from_sha` and `policy_activation_sha` to P1 | as in commit `e1e44ad2f2` | activation delegate | light |
| 17 | Validate | `uv run python -m scripts.governance.verify_iiac_policy_activation --repo . --require-in-force`; steps 1 commands again; KR-08 nodes green at the post-rebind SHA | activation delegate; runner for the nodes | light |
| 18 | R record | `git diff --name-only <G2> <R>` docs only, in `AFS_W4_03_R_DIFF_RECORD.md`; ladder row R; `History: preserve` (merge commit, never squash) so that P1 and R stay ancestors of `development` | record writer; publication by the guard or the Operator where reserved | light |

Order: 3 to 9 can run in parallel; 10 before 11 and 12 (AFS-W4-02 evidence input); 14 after 12; 15 to 18 in sequence.

After R, not part of this runbook: FCS and M3 re-pin (the ladder rows still name `277d417a70` for the previous G2; R17 and the EBH-7 nodes depend on the M3 rebind).
