# ECS-S1-16 Product ownership and integrity binding (R19): evidence record v2

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16)
- Answers: [INDEPENDENT_STATEMENT.md](INDEPENDENT_STATEMENT.md) (NOT ACCEPTED at `38e947003`, findings F-1..F-6). The
  earlier [EVIDENCE.md](EVIDENCE.md) stays as history.
- Base: `origin/development` at `b791a25aabc0bf62111cf157522d9cde20d311cb`.
- Product-final revision of this record (F-6): commit `db867ac505cd8f24be6122efc16c61356a5506f1`, tree
  `ee6af1ab28f9a3b073c5558b7a7cbc8b01b605d0` (base plus one product commit: `impact_map.py` and its generated
  `changed_since_impact_map.v1.json`). The evidence commit adds only files in this directory, so the product code and tests are
  those of this tree. Any later product change on `development` invalidates the result (Q6).
- Platform: Windows, Python 3.12.11, `uv run pytest -p no:randomly`, no xdist, no Docker. The goal test-claim command
  could not be used (it needs a goal id this session does not hold); no run was shared with another session.

**Producer verdict: NOT ACCEPTED (partial).** Run sets A, B, D pass. Run set C fails 3 tests (F-1, outside this
task's write set). The owner table, F-2, F-4 and F-5/F-6 are delivered below. The independent statement is not written
here.

## 1. Required gate set (F-5)

1. The policy's `required_checks` (`governance/merge_policy/protected_paths.yaml`, identical at every merge of the
   audit): `Regression gate / ci-smoke`, `boundary-gates / boundary-gates`. They run on the pull request, not here.
2. Run sets A, B, C, D below: every file of the earlier record plus the compat-x repin-delta file. No PR-time check
   runs the files of C and D (section 4), so they are required here by this record, not by the merge policy.

## 2. Run sets on the product-final tree (F-5, F-6)

| Set | Content | Exit | Result | JUnit SHA-256 |
|---|---|---|---|---|
| A | OTLP, P2C, strict GCA lifecycle, fail-closed endpoint (files of EVIDENCE.md section 2) | 0 | 98 passed, 1 warning | `79f33dbc985f1007ac2e220d3a16f6d9e20a86e49774169da894c367fc07f3ee` |
| B | authenticated strict GCA (ECS-S1-13) (files of EVIDENCE.md section 2) | 0 | 149 passed, 1 warning | `ffc8b381003ab7cd6fe9719cef2f61471b09df4d28cb6927d6351430ebec110a` |
| C | `harness_01/test_harness_01_gates.py`, `prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`, `roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py`, `pdc_x/xd/test_xd_12_evol_ent_audit.py` | 1 | 80 passed, 3 failed, 1 warning | `070e724ae76baec936e058854ad701eb8360b3942341c2fbaaaf60aa88a3ddd8` |
| D | `compat_x/test_compat_x_pdc_x_p7_repin_delta.py` | 0 | 25 passed | `72dc34a53a66cbf4014c72122e2481bde64368846daf5cc71995b64831dd0076` |

Failing in C: `test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`,
`test_replay_x_b6_r2_reconciliation_zero`.

Observation: in one earlier combined run at `4cc2afcb9` (all five files in one process, first run in a fresh worktree)
five compat-x tests failed; the same file passed alone, with the xd12 file, with the replay file, and in set D. Not
reproduced; reported as an unexplained flake, not as a pass or fail of D.

## 3. Findings

| Id | State | Detail |
|---|---|---|
| F-1 replay-x | **OPEN, not fixed here** | ECS-S2-03 re-pinned the earlier delta (the several hundred paths are gone). Two paths remain without a disposition: `intergrax/contracts/runtime_execution_context.py` and `intergrax/runtime/events/context_skill_recording.py`, both changed by #1627 (AFS-W3-19, 2026-12-11T19:30), after the re-pin. Closing needs an entry in `tests/qualification/roadmap_replay_x/_prod_delta_disposition.py` and the counters; that is outside the write set of this task. Owner `ROADMAP-REPLAY-X`. |
| F-2 PDC-X mapping | Closed | The two modules of the statement were already mapped by #1588 (explicit FULL-impact entries, left unchanged). The test then failed on six further modules changed after the earlier mappings (`adaptation_executor.py`, `policy_learning_approval.py`, `provider_invocation_lifecycle.py`, `provider_invocation_recovery_execution_validation.py`, `sqlite_provider_invocation_store.py`, `orchestration_consequential_effect_reliability_boundary.py`). They now map to named domain checks (exact-file rules in `impact_map.py`, generated JSON regenerated with `build_impact_map --emit-ssot`; no FULL entry, no exclusion, no change to the test). Basis of the choice: no manifest entrypoint names these modules (a text search of all entrypoint files found none), so the ids follow the domain precedent of the neighbouring rules: provider-invocation files to state_x durable-state and recovery gates (`ENT-A-STA-*`, `ENT-A-REC-*`) with `TEN-PROVIDER`, `TEN-RECOVERY`; the reliability boundary to `ENT-A-REL-*` and `ENT-A-GOV-*`; adaptive files to `ENT-A-EXE-*` and `ENT-A-GOV-*`; all with `ENT-A-BND-01`. This is a domain judgement, not a proven import analysis. Test file: 3 passed. |
| F-3 compat-x | Closed on this tree | Set D exits 0 (25 passed). Re-pinned by ECS-S2-01. |
| F-4 no gate bypass | Established for the policy's required set; findings in section 4 | |
| F-5 | Closed | Sections 1 and 2. |
| F-6 | Closed | Product-final revision above. |

## 4. Campaign-wide no-gate-bypass audit (F-4)

Method: `audit_no_gate_bypass.py` (read-only: `git log --first-parent`, `git rev-parse`/`show`, batched `gh pr list` in
12 h windows). Range: baseline `a3ca484201a870039925a07d756c21c3fc34400a` (ECS-S0-01) to `b791a25aa`. Output:
`NO_GATE_BYPASS_AUDIT.jsonl` (one row per commit), `NO_GATE_BYPASS_AUDIT_SUMMARY.json`, `RED_FILE_TRACE.json`. The
policy used for a merge is the file at its first parent.

Results (214 first-parent commits, 211 squash, 3 true merge commits):

- Policy: two versions; the required set is the same in both (`ci-smoke`, `boundary-gates`). The version changed at
  `38e947003` (#1578).
- Every one of the 214 rows has both required checks SUCCESS on the pull request head SHA; none was red, pending,
  missing or skipped; no non-informational, non-required check was non-green. `informational_non_green`: 16 merges with
  `governance-fast` not green (informational by policy, so not blocking).
- Skipped but not required: `ent-audit-fast`, `ci-enterprise`, the diagnostics and `gate-*` jobs skip on every pull
  request. These are the checks that would be needed to make red files red before merge; they never ran.
- GitHub itself enforced nothing: the `development` ruleset has no required status check, so the proof rests on the
  guard's policy and the recorded rollups, not on GitHub enforcement.
- Anomalies to note (findings, not explained away): (a) #1438 has two commits on the line: `b24b65530` (content, with
  the guard message) and `259e76b7b` (the commit GitHub records as merge commit, empty); (b) #1535 `0267b582f` is an
  empty squash commit; (c) 23 of 214 commits do not carry the guard's "through igx_gov" sentence in the message (the
  recent goal-engine and documentation PRs among them); that sentence is a heuristic, the check results are the same
  kind of evidence for them. No merge was found that skipped a required check by the policy of its time.
- Limits: the rollup holds the latest run per check on the PR head; a re-run replacing an earlier red cannot be seen. The
  squash commit's content equals the PR head only if the PR was not changed after its last check; not checked per PR.

How replay-x, compat-x and PDC-X files became red on `development`: none of the files of runs C and D runs in any
pull-request workflow (`.github/workflows` has them only in the manual `workflow_dispatch` qualification jobs PT-B01,
PT-B02, PT-V03, and the R15 node of replay-x there). So a required-green merge can and did change product paths those
gates observe. `RED_FILE_TRACE.json` shows the last change of each concerned module: #1573 (AFS-W3-22, 2026-12-11
10:47: the two Problem modules), #1619 (AFS-W3-18, 18:32: three provider-invocation modules and the reliability
boundary), #1621 (AFS-W3-18, 19:10: the two adaptive modules), #1627 (AFS-W3-19, 19:30: the two replay-x paths); each
with both required checks SUCCESS. These are red-by-design gaps in coverage, not bypasses of a required check. The earlier
compat-x and replay-x counter reds came the same way (changes after ECS-S2 repin bases) and were repinned in ECS-S2-01
and ECS-S2-03.

## 5. Owner table (acceptance 1)

| Area | One accountable owner | Source |
|---|---|---|
| Observability | `DOMAIN:OBSERVABILITY` | unchanged, EVIDENCE.md section 1 |
| Compatibility / replay | `COMPAT-X` | unchanged |
| W4 | `ARCH-FREEZE` | derived, see below |
| Evidence debt | `QUAL-X` | unchanged |
| Strict GCA | `PROD-Q` | unchanged |

W4 derivation (script `w4_owner_derivation.py`, output `W4_OWNER_DERIVATION.json`): the 186 W4 findings are 186 EDER
register rows (`enterprise_debt_register/register.jsonl`, `origin.id` equal to the finding id of
`ECS-S3-09/W4_ACCOUNTING.jsonl`). All 186 have `owner_status` CONFIRMED and `owner_ref` in the 55-id vocabulary
`owner_vocabulary.proposed.json` (CONFIRMED, DP-47 a). Their owners: `ARCH-FREEZE` 54, `OPERATOR` 35, `PDC-X` 10,
`ENT-AUDIT-X` 8, `PROD-Q` 7, `HARNESS` 7, then 37 others with 4 or fewer, 43 distinct ids in all. The confirmation
authority is OD-EQO-09=A (Operator, 2026-11-26): `eqo_closure/orchestration/EQO_ORCHESTRATION_STATE.json`
line 281 (`accepted_eqo_decisions`, `OD-EQO-09`); register reconciliation `enterprise_debt_register/reconciliation.json`
line 597; EC-14 D1 for the 132 `OPERATOR` rows. The specification groups the same area with ARCH-FREEZE: line 44
(`S-D`: "residue of EC-10..EC-13 delivered by ARCH-FREEZE").

Precise limit: no record names one owner for the W4 area as a whole. The id is derived, not recorded: `ARCH-FREEZE` is
the most frequent confirmed owner (54 of 186) and the owner the specification names for the delivered residue.
`OPERATOR` (35) is the second candidate; it is the decision authority for reserved decisions, which DP-47 does not
treat as a program owner, so it is not equally supported. `accountable_person` is null on all rows; no person is
named or invented. If the Operator wants a different id, only the Operator (DP-47: named assignments) can bind it.
`EC-09 / B2 owner` stays a historical stage label in the trace and is replaced by `ARCH-FREEZE` in this table only.

## 6. R19 element state on this tree

| # | Element | State |
|---|---|---|
| 1 | Write set / no unaccounted product change | Not met: F-1 open (set C) |
| 2 | Required gates pass | Not met: set C exit 1 (3 tests) |
| 3, 4 | Identifiable revision, traceable results | Met (revision, tree, commands, JUnit digests above) |
| 5, 6, 7, 8 | Integration branch, binding, ancestry, history | Base `b791a25aa` is on `origin/development`; this record only once merged |
| 9 | No gate bypass | Required set: no bypass found in 214 merges; see anomalies and limits in section 4 |
| 10 | Independent evidence | Pending: written by another agent after this record |
