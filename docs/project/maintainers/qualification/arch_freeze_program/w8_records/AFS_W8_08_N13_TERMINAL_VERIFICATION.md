# AFS-W8-08 terminal consistency check (N13)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-08 and Part IV (do not edit it). Prepared by AFS-W8-08-P478 (2027-01-01). Commands from [`W8_N13_TERMINAL_PREP.md`](../continuation/w8/W8_N13_TERMINAL_PREP.md).

`AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`; `Q/` = `docs/project/maintainers/qualification/`.

| Binding | Value |
| --- | --- |
| `<S>` (`FORMAL_CLOSURE_PUBLICATION_SHA`) | `1d6173e62b18d0bd141855d4ae7a4a98a6f75312` |
| M3 = FCS | `af686cd497310f2133eae49caac86428a2a77546` |
| G2 | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| R | `24831cb8d05be44ae176e6b7445c55ebad2aa9da` |

The checks were run locally by the authoring agent session on the clean tree of `<S>` (`HEAD` = `origin/development` = `<S>`), before any edit of this change. This is not an independent verdict. The command outputs are session files under `.tmp/session/p478/` and are not in git. No pytest, CI dispatch or `run_enterprise_audit` was run.

## Runs at `<S>`

Validators are under `scripts/governance/` unless a path is given. `<M>` = `Q/iiac_evidence/ARCH-FREEZE/RB-2/g9/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G9.json`.

| Check | Exit | Result |
| --- | --- | --- |
| `arch_freeze_ladder_check --head <S>`, all roles without `FORMAL_CLOSURE_PUBLICATION_SHA` | 0 | |
| the same with `FORMAL_CLOSURE_PUBLICATION_SHA`, tree of `<S>` | 1 | only that row missing |
| the same, with the ladder row of this change | 0 | no missing role, no violation |
| `git merge-base --is-ancestor <sha> origin/development` for AUDIT_BASELINE_2, G2, R, RB-2 P1 `4388aeea11`, M3, EVIDENCE/CERTIFICATION publication, pre-freeze ENT baseline `38db01540e`, `<S>` | 0 | all ancestors |
| `git diff --name-only G2 R` | 0 | `docs/` paths only |
| `verify_held_path_freeze --head <S>` | 0 | 0 held paths changed since G2 |
| `executable_identity_violations(M3, <S>)` (import of a test module, no pytest) | 1 | the eight accepted documentation paths |
| blobs of the predecessor closure table and of the VBN equivalence record, `<S>` against `72fdb1e9a8` (dossier binding) | 0 | identical (`36bef9c90d`, `7d5de39fb4`) |
| `arch_freeze_counters --expect closed` | 1 | 225 rows, 26 families: 205 PASS, 19 OPEN, 1 N/A, 0 BLOCKED; outside the allowed sets exactly `FRZ-DEBT-02`, `FRZ-DOC-06` |
| `scripts/qualification/ecap_section_2c_gate` (FREEZE, `--expected-sha` M3, `--as-of 2027-01-01`) | 0 | PASS, 0 findings, 0 blocker, 0 unclassified, 0 expired debt |
| `scripts/qualification/eder_freeze_counters.py --check` | 0 | 1073 rows, partial 0, `freeze_ready` true |
| `scripts/maintenance/check_arch_freeze_manifest_drift.py check` | 0 | manifests of G2 match the HEAD tree |
| `verify_iiac_policy_activation --repo . --require-in-force` | 0 | `IN_FORCE_PRODUCT_CERTIFIED` |
| `verify_iiac_policy_activation` | 0 | |
| `verify_iiac_audit_manifest <M> --require-handoff-template` | 0 | |
| `verify_iiac_role_separation <M> --strict-product-diff` | 0 | |
| `verify_iiac_manifest_artifacts <M> --profile final` | 0 | 0 warnings |
| `verify_iiac_g0_inventory_completeness` | 0 | |
| `verify_iiac_manifest_corpus --repo .` | 0 | 61 manifests |
| `verify_iiac_delegation_refs governance/tickets/T-IGX-*.md` | 1 | 28 errors, 240 warnings; see below |
| `lint_iiac_closure_regex` (default targets; and the closure publication file) | 0 | 0 matches |
| `gh ruleset check main` | 0 | pull request rule, no deletion, no non-fast-forward; required `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates` |
| `git grep` of `OD-ARCH-FREEZE-01`, `OD-AF-15`, `OD-AF-16b` in the decision register at `<S>` | 0 | rows present |
| `verify_arch_freeze_plan_traceability` | 0 | FRZ=225, families=26 |
| `scripts/qualification/evol_x_closure_publication_preflight.py` | 0 | gates A and B PASS |
| `scripts/qualification/ent_audit_x_formal_closure_preflight.py --gate A` / `--gate B` | 1 / 1 | four and five errors (DF-307) |

**Delegation findings.** The 28 errors fall on exactly the 28 tickets of [`AFS_W2_06_HISTORICAL_DELEGATION_RESIDUE.md`](../../AFS_W2_06_HISTORICAL_DELEGATION_RESIDUE.md), one per ticket, compared by ticket; no ticket is missing or added. Rows 1-5 are reported as `DELEGATION_UNTRACKED_PATH`, which that record names as the same residue row.

**ECAP report.** The input report of run `52692153793` is off-git (evidence directory outside the repository), SHA-256 `f95b121c36dd9946a2d646188409a221d66e46540a2a323e25e34e673866a9a0`. The classification file is in git (`AFP/w7_records/AFS_W7_03_AF686CD4_evidence/ecap_2c_classification.json`).

## N11 in detail

- **Difference M3..`<S>`.** 231 paths: 230 under `docs/`, one under `tests/`, none in product code, `scripts/` or a held path. The one path is `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`; `git diff M3 <S> -- tests/` shows one changed line: `accepted_baseline_sha` from `38db01540ecb797108ae6d9a054f23205f96f675` to `af686cd497310f2133eae49caac86428a2a77546`.
- **Origin.** Commit `b359163c98ac265ff2d67f051ec6359305cd5369` (PR 2445), the baseline promotion named by OD-AF-118 point 7 (route), OD-AF-121 point 1 (delegation signature) and the ladder row `ACCEPTED_BASELINE_SHA`. The file is on the identity allowlist (OD-AF-17 option A).
- **Use of the field by the audit path, read in code only (not run).** In a `CHANGED-SINCE` run `intergrax/platform/enterprise_audit/runner.py` loads the baseline; `accepted_baseline_sha` is reported as the report label `baseline_sha`, and its ancestry is checked only in the certifying `FREEZE` mode. Check selection uses `--since-sha`, not the pin; baseline drift compares finding ids, not the SHA. By the same reading the JSON file adds no check to the selection.
- **Audit run.** The [AFS-W8-01 run](AFS_W8_01_CHANGED_SINCE_AUDIT.md) (31/31 PASS) ran at `419a3b169d1776a0bd1471ea052206127857e778`, before the pin changed. No new audit was run at `<S>`, because it executes pytest and no consent exists. The selection at `<S>` is therefore not claimed to be identical to the one that ran.
- **Ruling (orchestrator, not the Operator).** Under the Operator's general authorisation of 2027-01-01, and not as a reserved act, the orchestrator rules that the one `tests/` path is a one-field data record, not test code, and that N11 rests on the record plus the equivalence above (OD-AF-124 orchestrator decision (b)). DF-308 carries the confirmation after CLOSED.

## N1-N13

"Met (scoped)" means the condition holds only inside the stated limits; no scoped entry is an unscoped PASS.

| N | Evidence at `<S>` | Verdict | Scope limits |
| --- | --- | --- | --- |
| N1 | ladder check exit 0 with the row of this change; RB-2 phases and ENT baselines by reading (R row, P1, publication commit, pre-freeze `38db01540e`, post-freeze `af686cd4`) | MET | the `FORMAL_CLOSURE_PUBLICATION_SHA` row is necessarily in this follow-up, not in `<S>` |
| N2 | ancestry, `git diff G2 R`, held-path guard, identity function | MET (scoped) | the clause "empty" is not literally true: eight documentation paths accepted through CLOSED (DF-301) |
| N3 | predecessor closure table unchanged against the dossier binding; dossier row N3 | MET (scoped) | scoped predecessor closures travel with it; roadmap row `QUAL-X-P0` is not CLOSED (DF-306); not re-audited here |
| N4 | counters run: 225/26, 0 BLOCKED, TEN all PASS | MET (scoped, by decision) | `FRZ-DEBT-02`, `FRZ-DOC-06` stay OPEN, not PASS (OD-AF-118 point 4); six `FRZ-EVOL` rows keep `SCOPED` labels (DF-305); `FRZ-FRZ` rows rest on `PASS_SCOPED` verdicts |
| N5 | VBN equivalence record unchanged against the dossier binding | MET (scoped) | seven verdicts by equivalence, with that record's limits; not re-run |
| N6 | `ecap_section_2c_gate` exit 0 at M3 on the off-git report | MET (scoped) | "Path B" and "historical PASS is not current-head PASS" limits; report outside git |
| N7 | `eder_freeze_counters.py --check` exit 0 | MET (scoped) | accepted residuals are not fixes; DF-251 and DF-300 open; nothing freezes the register (F-W803-06) |
| N8 | drift gate exit 0 | MET (scoped) | versioning gate read narrowly (DF-302) |
| N9 | activation in force; IIAC validators; `_CLOSURE` lint | MET (scoped) | delegation validator exits 1 on the 28 historical findings, which are not valid delegation evidence |
| N10 | live ruleset of `main` read; trials, PT-AUD-ENFA PASS and enforcement on `development` by the records cited in dossier row N10 | MET (scoped) | trials and audit not repeated; GitHub enforcement is on `main` only (AF-SPEC-C3) |
| N11 | section above | MET (scoped): record plus equivalence | no audit run at `<S>` (DF-308); six dependency merges after M3 were not stopped by the policy (F-W803-05) |
| N12 | register rows for the three decisions and their `-APPLIED` rows; OD-AF-122, OD-AF-123 | MET | given in advance and applied by an agent session; original rows keep their status (append-only register) |
| N13 | this record | MET (scoped) | N1-N12 hold with the limits of their rows |

Count: MET 2 (N1, N12); MET (scoped) 11 (N2-N11, N13); not met 0.

## Residuals that travel with CLOSED

None of these is a PASS.

- DF-305, DF-306, DF-307, DF-308 ([deferred findings](../ARCH_FREEZE_DEFERRED_FINDINGS.md)).
- The two excluded rows `FRZ-DEBT-02` and `FRZ-DOC-06`.
- AFS-W8-02 audit findings F-W802-001..008 (001 to 006 `OPEN_SCOPED`, 007 and 008 informational; [run record](AFS_W8_02_CERTIFYING_RUN_RECORD.md)).
- The declared residuals table of the [admission dossier](../ARCH_FREEZE_W8_ADMISSION_DOSSIER.md).

## Result

N1-N12 re-verified at `<S>` with the limits above; N13 true (scoped). The step 7 application is [OD-AF-125](../operator_decisions/OD-AF-125-APPLICATION-OF-OD-AF-122-STEP-7-AT-1D6173E6-2027-01-01.md). Not claimed: production readiness, live qualification, scenario readiness.
