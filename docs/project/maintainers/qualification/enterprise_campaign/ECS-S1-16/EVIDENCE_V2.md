# ECS-S1-16 Product ownership and integrity binding (R19): evidence record v2

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16)
- Answers: [INDEPENDENT_STATEMENT.md](INDEPENDENT_STATEMENT.md) (NOT ACCEPTED at `38e947003`, findings F-1..F-6). The
  earlier [EVIDENCE.md](EVIDENCE.md) stays as history.
- Base: `origin/development` at `b791a25aabc0bf62111cf157522d9cde20d311cb`, then merged with `origin/development` at
  `aa63f458573ff60e36dd1d215a150236331ae95c` (merge commit `b99b16f7d49e828ce41fa2db7f11fa0ca3448277`).
- Product-final revision of this record (F-6): commit `60e7d0f6c09b3d20787a362fe98262a727365178`, tree
  `857532ede78bfec4768774f346c7416755ac2cf0`. Product and test changes of this branch: `impact_map.py` and its generated `changed_since_impact_map.v1.json`
  (F-2), and one disposition row in `tests/qualification/roadmap_replay_x/_prod_delta_disposition.py` (F-1). The evidence
  commit adds only files in this directory. Any later product change on `development` invalidates the result (Q6).
- Platform: Windows, Python 3.12.11, `uv run pytest -p no:randomly`, no xdist, no Docker. The goal test-claim command
  could not be used (it needs a goal id this session does not hold); no run was shared with another session.

**Producer verdict: NOT ACCEPTED (partial).** On `60e7d0f6c` run sets A, B, C and E pass; set D (compat-x repin-delta)
fails 4 tests, caused by `development` (#1649), not by this branch (F-3 reopened, outside this task's write set). The
owner table, F-1, F-2, F-4 and F-5/F-6 are delivered below. The independent statement is not written here.

## Merge of `development` on 2026-12-12 (item stays NOT ACCEPTED)

- [INDEPENDENT_VERDICT.md](INDEPENDENT_VERDICT.md) gives **NOT ACCEPTED** (V-1..V-7) on this record. Merging the pull
  request publishes the record only; it does not accept ECS-S1-16.
- On 2026-12-12 `origin/development` at `becd3238eea828e198946ea711872d1dd83a77eb` was merged into the branch (branch
  head before the merge: `5ce645866ea1c38d054106607b1b223c34e9221a`).
- One conflict, in `_prod_delta_disposition.py`. `development`'s file is taken unchanged: #1693 (ECS-S2-01-RP2) added
  its own disposition row for `sqlite_provider_invocation_store.py` (`_afs_w2_09_prod_delta.py`), which supersedes
  this branch's `_ECS_S1_16_ROWS`. This branch no longer changes that file (the CRLF form of V-5 is gone with it). The
  F-1 text and section 2 below describe the pre-merge tree.
- The results below are of `60e7d0f6c`, not of the merged tree. Set D was not rerun after the merge, and neither were
  sets A, B, C and E; no result is claimed for the merged tree. #1693 also re-pinned COMPAT-X, but without a rerun of
  set D this record does not change F-3 or R19 element 2.

## 1. Required gate set (F-5)

1. The policy's `required_checks` (`governance/merge_policy/protected_paths.yaml`, identical at every merge of the
   audit): `Regression gate / ci-smoke`, `boundary-gates / boundary-gates`. They run on the pull request, not here.
2. Run sets A, B, C, D below: every file of the earlier record plus the compat-x repin-delta file. No PR-time check
   runs the files of C and D (section 4), so they are required here by this record, not by the merge policy.

## 2. Run sets on the product-final tree (F-5, F-6)

All results are of revision `60e7d0f6c09b3d20787a362fe98262a727365178` (merge of `development` `aa63f4585` plus this
branch's product commits). The sets were run once each, in the order A, B, C, D, E.

| Set | Content | Exit | Result | JUnit SHA-256 |
|---|---|---|---|---|
| A | OTLP, P2C, strict GCA lifecycle, fail-closed endpoint (files of EVIDENCE.md section 2) | 0 | 98 passed, 1 warning | `1e91713f70f58c321133b7a1f3f6ed15c5484c95638a2aae657322d1baf85738` |
| B | authenticated strict GCA (ECS-S1-13) (files of EVIDENCE.md section 2) | 0 | 149 passed, 1 warning | `2f4b80265f09fe61ceaa838da02f437850a88523be32b908cd4d76091d0f915d` |
| C | `harness_01/test_harness_01_gates.py`, `prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`, `roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py`, `pdc_x/xd/test_xd_12_evol_ent_audit.py` | 0 | 83 passed, 1 warning | `036b94956f093df4052a11e78588d046a1707625ce37895d6eea1271edc61d9a` |
| D | `compat_x/test_compat_x_pdc_x_p7_repin_delta.py` | 1 | 21 passed, 4 failed | `dbfce2f9493854a838c0f857b48b12062791757bcc21e254af3919707682c457` |
| E | `ent_audit_x/unit/test_changed_since_impact_map.py` | 0 | 11 passed | not recorded |

Also run on the same tree before the commit: `roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py` and
`test_ec03_prod_delta_disposition.py` (48 passed), and `test_afs_w3_18_provider_invocation_tenant.py` with the dual-SQLite
restart qualification file (23 passed). Sets A and B were rerun because the merge changed the provider-invocation store.

Failing in D (assertion text from the run): the legacy-projected pin `1989 == 1987`, the remainder fingerprint, the current-head
inventory gate at the repinned counters, and a balanced-substitution probe (`7585 == 7583` raw candidates). The inventory
holds two raw candidates more than the pin of ECS-S2-01 (7583): in `sqlite_provider_invocation_store.py` the
`version.constant` `_LEGACY_SCHEMA_VERSION` and the `migration.mechanism` entry, both added by #1649 (AFS-W2-09). This
branch does not touch that file; the attribution is from the candidate ids, not from a run on bare `development`. A re-pin
of the compat-x counters is outside this task's write set and is not done here.

Open observation (not a pass): in the first combined run at `4cc2afcb9` (all five files in one process, first run in a
fresh worktree with a just-created `.venv`, 287 s) five compat-x tests failed, among them
`test_the_legacy_projected_pin_matches_the_reconciliation_closure`,
`test_the_remainder_fingerprint_is_recomputed_from_the_current_inventory`,
`test_the_current_head_inventory_gate_is_green_at_the_repinned_counters`,
`test_hidden_removal_of_an_added_candidate_fails_the_inventory_gate` and
`test_a_balanced_substitution_of_an_added_candidate_fails_with_a_fingerprint_violation`. The failure text was not captured
and nothing else ran at the same time. The same file passed alone, with xd12, with replay-x and as set D at `8ed6de4f1`.
Four of the five names equal the failures now, but at `4cc2afcb9` the inventory was not yet changed by #1649, so the
cause there is unexplained.

## 3. Findings

| Id | State | Detail |
|---|---|---|
| F-1 replay-x | Closed on this tree | Cause: the first version of this record ran on a stale base (`b791a25aa`) that lacked ECS-S2-03 (#1651), so two paths of #1627 showed up as unscoped. After merging `development` (`aa63f4585`) the re-pin base is `4cc2afcb9`, those two paths are out of the delta, and the gate reports exactly one path: `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py` (#1649). Read from its diff: tenant id required for tenant reads, a conflict for an existing invocation id of another tenant, in-place schema 1 to 2 migration. This is a behaviour change of an accepted-scope store for tenant-less or cross-tenant callers; payload, serialisation and ordering are unchanged. One path-exact disposition row was added (`_ECS_S1_16_ROWS`, regression file `test_afs_w3_18_provider_invocation_tenant.py`, head `aa63f4585`). The repin base, thresholds and gate logic are unchanged. It is a disposition, not an independent replay. |
| F-2 PDC-X mapping | Closed | The two modules of the statement were already mapped by #1588 (explicit FULL-impact entries, left unchanged). The test then failed on six further modules changed after the earlier mappings (`adaptation_executor.py`, `policy_learning_approval.py`, `provider_invocation_lifecycle.py`, `provider_invocation_recovery_execution_validation.py`, `sqlite_provider_invocation_store.py`, `orchestration_consequential_effect_reliability_boundary.py`). They now map to named domain checks (exact-file rules in `impact_map.py`, generated JSON regenerated with `build_impact_map --emit-ssot`; no FULL entry, no exclusion, no change to the test). Basis of the choice: no manifest entrypoint names these modules (a text search of all entrypoint files found none), so the ids follow the domain precedent of the neighbouring rules: provider-invocation files to state_x durable-state and recovery gates (`ENT-A-STA-*`, `ENT-A-REC-*`) with `TEN-PROVIDER`, `TEN-RECOVERY`; the reliability boundary to `ENT-A-REL-*` and `ENT-A-GOV-*`; adaptive files to `ENT-A-EXE-*` and `ENT-A-GOV-*`; all with `ENT-A-BND-01`. This is a domain judgement, not a proven import analysis. Test file: 3 passed. |
| F-3 compat-x | **Reopened, not fixed here** | Set D fails 4 tests on this tree (section 2): `development` at `aa63f4585` carries two inventory candidates (#1649) beyond the ECS-S2-01 pin. Needs a re-pin of the compat-x counters and fixture; outside the write set. |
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
| 1 | Write set / no unaccounted product change | Met on this tree for replay-x (F-1 disposition row); the mapping is a domain judgement |
| 2 | Required gates pass | Not met: set D exit 1 (4 tests, #1649); A, B, C, E pass |
| 3, 4 | Identifiable revision, traceable results | Met (revision, tree, commands, JUnit digests above) |
| 5, 6, 7, 8 | Integration branch, binding, ancestry, history | Base `b791a25aa` and merged `aa63f4585` are on `origin/development`; this record only once merged |
| 9 | No gate bypass | Required set: no bypass found in 214 merges; see anomalies and limits in section 4 |
| 10 | Independent evidence | Pending: written by another agent after this record |
