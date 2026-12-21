# AFS-W7-16 independent review: FRZ-REG-05 re-pinned counters at M3 026479a835588a281517cf302e390e6770b725bc

Reviewer: independent reviewer, read-only (no tracked file changed, no commit). Branch `afs-w7-16-reg05-review` at M3 (`git rev-parse HEAD` = M3). Authors of the re-pins: not me.
Work files: a local work folder (not published) (scripts, JUnit, logs).

## Counter table

| Counter | Old | New | Commit(s) | Recomputed at M3 | Method | Judgement |
|---|---|---|---|---|---|---|
| TENANT-X `TENANT_X_REPLAY_HEAD_CARRIER_TOTAL` (tenant class-field carriers) | 819 (91649e5d88) | 890 | 817d41db1b 831; 17ee001ee5 837; da5ca5b53f 839; 40dc5915a3 849; 98892d9f8f 875; 9ad60aada5 880; f94756388e 881; ec29c10fdd 887; 47d29bd285 888; fa40bf2042 890 (last change; nothing since) | 890 (890 AST nodes = 890 unique ids) | own AST scan (`ten_count.py`: `git ls-files` of intergrax/agents/applications, same exclusion rules, ClassDef AnnAssign named tenant_id/tenant/tenant_scope/principal_tenant_id); `ten_hist.py` repeats it with `git cat-file` at every pin commit | Correct. My count equals every historic pin value (819, 831, 837, 839, 849, 875, 880, 881, 887, 888, 890) and M3. Increases are new real tenant-field classes (ADAS carriers, AsyncTaskHandle, RuntimeEventView, provider-invocation, HarnessRunRequestV1, DelegatedInvocationCorrelationQuery, ActivationOperation, SearchEvaluation, SelectionReport, ...); two moves (harness_principal, lab_fastapi) are path relocations with no net duplicate. No duplicate id. Legitimate registered additions. |
| TENANT-X `TENANT_X_FINAL_IMMUTABLE_CARRIER_TOTAL` | 800 | 800 | unchanged | n/a | - | Unchanged; delta 90 = 890-800 is derived. |
| COMPAT-X `ACCEPTED_CURRENT_HEAD_RAW_CANDIDATES` | 7612 | 7640 (+28) | fa40bf2042 (earlier steps 7417, 7505, 7565, 7583, 7585, 7597, 7609, 7612) | 7640, 7640 unique ids | repo `build_closed_world_report()` run directly (not the pin assertion) plus id-level fixture diff | Correct at M3. Not method-independent of the test builder (see limits). |
| COMPAT-X `REPLAY_X_ACCEPTED_REMAINDER_RAW_CANDIDATES` | 7611 | 7639 | fa40bf2042 | = raw 7640 - 1 (arithmetic; fingerprint checked by the passing P7 test) | test run | Consistent. |
| COMPAT-X `ACCEPTED_CURRENT_HEAD_SEMANTIC_SURFACES` | 2102 | 2130 (+28) | fa40bf2042 | 2130 | `build_closed_world_report().semantic_surfaces` | Correct. |
| COMPAT-X `ACCEPTED_CURRENT_HEAD_LEGACY_PROJECTED_SEMANTIC_SURFACES` | 2005 | 2033 (+28) | fa40bf2042 | not recomputed outside the test | covered only by passing `test_compat_x_pdc_x_p7_repin_delta.py` and persisted/semantic gates | Consistent via test; not independently recomputed. |
| COMPAT-X `ACCEPTED_CURRENT_HEAD_EXCLUSIONS` | 5510 (6335b168d9; earlier 5357..5508) | 5510 | unchanged at P27 | 5510 | closed-world report | Correct. |
| COMPAT-X +28 composition | - | - | fixture `repin_pdc_x_p7_delta.json` fa40bf2042 vs 6335b168d9 | added candidate ids +56 new/-24 dropped (net +32), removed-candidate ids +4: net +28 | json diff | Increase = 10 `const...SCHEMA_*` version constants, 14 `defect.persisted` ADAS search_controller classes, 3 shim, 1 migration, wire call sites (28 new, 24 dropped as re-keyed). Every id carries a group and owning product commit (P69, P64, P67, AHS-W3-04, AHS-W4-01 ...). All source files exist at M3; no id duplicates. Legitimate, attributed additions; the 14 `defect.persisted` ids are open persisted-without-version defects registered on purpose, not hidden. |
| COMPAT-X post-pin change | - | - | 29b8ab4e32 | counters unchanged | `git diff fa40bf2042 026479a835` on compat_x/fixtures | Only 3 `package_wiring.py` wire exclusion ids re-keyed by line (416->425, 463->472, 455->464), and a typing cleanup in `_compat_x_persisted_schema_reconciliation.py`. No count moved. |
| STATE-X explicit mechanism classifications (`EXPLICIT_MECHANISM_CLASSIFICATIONS` entries) | 203 (9c7d59f880, 2026-11-13) | 217 | 48391aba7e +5.. through 45b8f96997; M3 unchanged | 217 keys, 217 unique, 0 dup, 0 removed | own regex over the dict keys at each commit; every key's target file/symbol exists at M3 | 14 additions, all real durable stores or ledgers (7 sqlite_* store paths, SQLiteAdasAggregateAccounting, ExecutionAggregateAccounting, IssuedPackageLedger, ProposalStoreIssuedLedger, PairwiseUsageLedger, ProcessRestartDurableCheckpointStore). Legitimate. |
| STATE-X numeric pin | - | - | none | n/a | grep and `git log -G` on tests/qualification/state_x since 2026-09 | I found no re-pinned numeric counter in STATE-X (only `== 20` families and `== 15`/`18` matrices, unchanged since Oct). The STATE-X "counter" is the classification count above plus run counts. |

## Commands and exit codes
- `git fetch origin development` 0; `git switch -C afs-w7-16-reg05-review 026479a8...` 0; HEAD = M3.
- `uv sync --locked` 0.
- `uv run --no-sync python -m pytest tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py ..._persisted_schema_reconciliation.py ..._inventory_gates.py ..._ec04_compat_exact_delta_negative_controls.py -q -rs -p no:randomly -o cache_dir=<pytest cache dir> --junitxml=reg05_work/compat.xml`: exit 0, 95 passed.
- `... tests/qualification/tenant_x/test_tenant_x_p0_current_head.py test_tenant_x_replay_carrier_reclassification.py test_tenant_x_delta_scoped_gate.py ... tenant.xml`: exit 0, 41 passed.
- `... tests/qualification/state_x/test_state_x_final_r1_closed_world.py test_state_x_final_r1_r1_soundness.py test_state_x_catalog_matches_accepted_verdict.py ... state.xml`: exit 0, 60 passed, 1 skipped (`test_state_x_final_r1_r1_soundness.py:168` "baseline worktree not present; operator may add at 4ed4c01d").
- `python ten_count.py` 0 (890); `python ten_hist.py <11 pin commits>` 0; builder one-liner 0 (7640/5510/2130, unclassified 0). `git status --short` empty after all runs.

## Not checked / limits
- COMPAT-X recount uses the repo's own `build_closed_world_report`, so it is independent of the pinned constants but not of the discovery method. I did not rewrite the COMPAT-X discovery (shim heuristics, wire/exclusion classification) independently.
- Legacy-projected 2033 and the REPLAY-X remainder fingerprint were checked only through the passing tests.
- STATE-X: no independent rediscovery of durable mechanisms. A crude `sqlite3` file scan found 29 of 61 sqlite-using files not named by an explicit key; they are presumably covered by family inventory or other tables, but I did not verify that (the closed-world gate passes, that is the only evidence).
- The closing record's run counts (COMPAT 370, STATE 748+5 skipped, TENANT 222, CONFIG 199) come from sharded local runs whose JUnit is not committed; I did not reproduce those shards and ran only the targeted pinning files above. CONFIG-X not reviewed (not in the row delta).
- Skipped STATE-X baseline test (baseline worktree 4ed4c01d absent) was not run.
- The re-pin author identity was not established beyond commit authorship (all commits show the same git user); independence rests on my not having written them.
- Whether the Operator accepts the +28 COMPAT defect.persisted candidates as policy (open persisted-without-version defects) is not decided here.
- No row status judged; only the counters.

## Wording note for the record
The closing record (AFS_W7_05_M3_ROW_CLOSING_RECORD.md section 2) and the delta text call STATE-X counters "re-pinned". At M3 STATE-X has no re-pinned numeric constant; the registry that grew is the explicit mechanism classification (203 -> 217). A correction of wording is advisable.

## Overall: PASS (scoped)
The TENANT-X counter (890) is recomputed by an independent method at M3 and at every historic pin; the COMPAT-X counters (7640 raw, 5510 exclusions, 2130 semantic) are recomputed at M3 with the repo builder and the +28 is id-exact attributed to product commits with no unregistered or duplicate surface; the STATE-X registry growth (+14) is unique, resolvable and legitimate; all targeted pinning tests pass (196 passed, 1 skipped). PASS holds only for the scope above; COMPAT-X discovery independence, legacy-projected 2033 and STATE-X closed-world rediscovery are listed as unchecked.
