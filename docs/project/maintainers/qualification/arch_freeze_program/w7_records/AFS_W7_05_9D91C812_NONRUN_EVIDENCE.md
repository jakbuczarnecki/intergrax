# AFS-W7-05: evidence other than test runs, regenerated at the M3 candidate 9d91c8120c

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`
Item: AFS-W7-05-P71

- NEW (M3 candidate): `9d91c8120c83b6de36e1d7f164f78e351ee97002`.
- OLD (previous M3): `026479a835588a281517cf302e390e6770b725bc`.
- Documents head of the runs: `a804d6593af265adb1da876f7bfa9343d6b3f91d`. `git diff --name-only NEW HEAD` listed only paths under `docs/`, so the code and tests run here are those of NEW.

**M3 is not pinned; this record states no verdict and changes no status.** Run on 2026-12-24. Files named below are in [`AFS_W7_05_9D91C812_NONRUN_evidence/`](AFS_W7_05_9D91C812_NONRUN_evidence/), digests in `SHA256SUMS.txt`.

No red result was observed. No product code, test, script, register or checklist was changed.

## A. INV-27 probes (EV-0272; OD-AF-47 ruling 7)

The three scripts of `AFS_W7_10_INV27_PROBES_M3_evidence/` were copied to `.tmp/p71/` and run **unchanged** (script sha256 equal to the previous ones). Command per probe:

`uv run --no-sync python -m pytest .tmp/p71/probe_inv27_F.py -q -s -p no:randomly -c pyproject.toml --rootdir=. --basetemp=.tmp/pt/<n> -o cache_dir=.tmp/p71/pc --junitxml=.tmp/p71/junit_F.xml`

`--rootdir` and `--basetemp` are the only additions to the previous command.

| Probe | Exit | Result | Observation the probe exists for | Against OLD |
|---|---|---|---|---|
| `nexus_hitl` | 0 | 13 passed | Unanswered, abandoned or cancelled request: the guarded effect does not run (asserts `effects == 0`); the canonical approval control runs it once | Same effects and result counts; four refusal types differ (below) |
| `external_operation_gate` | 0 | 17 passed | The admission gate refuses without human approval, provider calls 0 | Same |
| `recovery_human_decision` | 0 | 5 passed | Recovery waiting for a human dispatches nothing | Same (`UNAVAILABLE ESCALATED port_calls=1`, `CONFLICT WAITING_FOR_HUMAN`) |

Differences in the `OUTCOME` lines of `nexus_hitl` (printed exception class and message):

| Node | At OLD | At NEW |
|---|---|---|
| `path1_resume_without_human` | `ValueError Invalid task transition: waiting_for_human -> classified` | `UnusableHumanAnswerError answer to a paused task carries no usable verdict` |
| `path2_raw_verdict` | same `ValueError` | `UnusableHumanAnswerError`, same message as above |
| `path3_metadata_only` | `HitlCheckpointRestoreError approver evidence missing during HITL checkpoint restore` | `UnusableHumanAnswerError`, same message |
| `path3_metadata_and_raw_verdict` | same `HitlCheckpointRestoreError` | `UnusableHumanAnswerError`, same message |

`UnusableHumanAnswerError` is at `intergrax/runtime/human/pause.py:133`. The previous README limit "some resume refusals are structural (`ValueError`)" does not describe these four nodes at NEW. The observation node is unchanged: `raw_approve_with_approver: state=COMPLETED effects=1 review_runs=1` (a supplied answer, not an absence path). The other limits of the previous README were not re-examined.

## B. PLG-01 and PLG-04 inventories (EV-0273)

### PLG-01

Commands: `rg -n --glob '*.py' 'class \w*Evaluator\w*\(.*Protocol' intergrax agents applications` (exit 0); multi-line variant with `rg -nU` and `'class \w*Evaluator\w*\(\s*\n[^)]*?Protocol'` (exit 1, no match); the single-line search repeated on `testing_support`; the same pattern at OLD with `git grep -nE`.

- Added 0, removed 0, changed 0. Unchanged: **25** Protocols in `intergrax/`, each at the file and line of the record (`plg01_single.txt`, `inventory_lines.txt`).
- Outside the 25, as recorded: one test fake under `agents/.../tests/fakes` (same line) and three in `testing_support/` (same lines).
- The OLD and NEW outputs of the single-line search over the three product roots are identical.

### PLG-04

Commands: `plg04_sweep.sh.txt`, run on NEW (checkout) and on OLD (`git archive OLD intergrax agents applications`). Sweep 1 uses the regular expression printed in the record. The record describes patterns 2 to 4 in prose only; the expressions in the script are this producer's reconstruction.

| Sweep | Raw lines at NEW |
|---|---|
| identifier comparison | 110 (the record states 110) |
| enum member comparison | 4 |
| `match provider` statement, `case "<vendor>"` | 0 (the record states 0) |
| dict dispatch tables | 8 |
| table lookups | 19 |

- OLD and NEW sweep outputs are byte-identical: added 0, removed 0, changed 0.
- **79** `file:line` citations of the record inventory: all unchanged at NEW; none differs from the record pin `aabbddf4` (`inventory_lines.py.txt`, `inventory_lines.txt`).
- Activation citations read by hand at NEW, matching: `llm_provider_registry.py:60,61,221`; `llm_resolver.py:416-421,452,231`; `llm_provider.py:22`; NT-WB-01 line 46 and NT-WB-03 line 158 (not run here).
- Sweeps 1 to 4 are pattern-based, not a completeness proof, as the record says.

Drift check of both records, at NEW: `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .`, exit 0, "the final manifests of G2 ac333eac83a428f0db1f986fe63234cfb826320f match the HEAD tree" (the records name G2 `aabbddf4`).

## C. Re-pinned counters of FRZ-REG-05 (EV-0267)

| Counter | OLD, as recorded | NEW, computed | Pinned in the repository at NEW |
|---|---|---|---|
| TENANT-X head carrier total | 890 | **891** (891 unique ids) | 891 |
| TENANT-X final immutable carrier total | 800 | not recomputed (historic constant) | 800 |
| COMPAT-X raw candidates | 7640 | **7642** (7642 unique ids) | 7642 |
| COMPAT-X accepted remainder | 7639 | **7641**, fingerprint equal to the pin | 7641 |
| COMPAT-X semantic surfaces | 2130 | **2132** | 2132 |
| COMPAT-X legacy-projected surfaces | 2033 | **2035** | 2035 |
| COMPAT-X exclusions | 5510 | **5510** | 5510 |
| COMPAT-X unclassified | 0 | 0 | none |
| STATE-X explicit mechanism classifications | 217 | **217** (217 unique; same keys as OLD) | no numeric pin |

Commands (all exit 0):

- `python .tmp/p71/ten_count.py <OLD|NEW>`: own AST scan; at OLD it gives 890, the recorded value. The one added carrier at NEW is `intergrax/queueing/providers/kafka/kafka_delivery.py::KafkaEnvelope.tenant_id`; none removed.
- `python .tmp/p71/state_count.py <OLD|NEW>`: regular expression over the dict keys.
- `PYTHONPATH=. uv run --no-sync python .tmp/p71/compat_count.py`: the repository `build_closed_world_report` (not independent of the discovery method). The legacy-projected value and the remainder fingerprint are computed here directly; the previous review covered them by test only.
- Pinning files the previous review names, one area per run, `-q -rs -p no:randomly`: COMPAT-X four files, **95 passed**; TENANT-X three files, **41 passed**; STATE-X three files, **60 passed, 1 skipped** (`test_state_x_final_r1_r1_soundness.py:168`, baseline worktree `4ed4c01d` not present, as at OLD). The previous TENANT-X command is abbreviated with `...`; only the three files it names were run.

`junit_state.xml` (the STATE-X pinning run) was republished (AFS-W7-05-P84): the path placeholder put in by the publishing step was not escaped, so the file was not well-formed XML. The one occurrence is now `&lt;repo&gt;`; no test was re-run and the rest of the file is byte-identical. SHA-256 old `0215e4365f0221c897d49120140316558907c1d80d45b2a0162b709f78ec52a8`, new `73e60d0882067c04ec3a882e1fa07c2cfcf427091b39c1144182834925ffbfd9`. It parses with 61 tests, 0 failures, 0 errors, 1 skipped. `publish.py.txt` was corrected in two places: it now escapes the placeholder in XML files, and its `hostname` pattern, which the publishing step had rewritten in its own published copy, is shown as it ran.

Pin changes between OLD and NEW come from `0d59e480a2`, `d00a209a9f`, `822d9c81be`, `b79d612bbd`. The attribution of the added COMPAT-X ids was not examined. CONFIG-X is named in the scope item but the previous counter review did not count it; it is not counted here.

## D. Repository rulesets, live read (EV-0270; FRZ-AUD-10)

`gh api repos/{owner}/{repo}/rulesets`, then `.../rulesets/<id>` for each (read only, exit 0). The live list holds the same three ids as the previous snapshot.

| Ruleset | Name | Against `AFS_W7_05_M3_evidence/` |
|---|---|---|
| 20844442 | Protect main | unchanged (no changed key) |
| 26765454 | Protect release tags | unchanged |
| 26771061 | Protect development | unchanged |

The comparison (`ruleset_compare.txt`) was made on the raw responses. In the published `ruleset_<id>.json` files the repository owner login is replaced by `<owner>`.

## E. AFS-W7-17 residual qualification against the delta (EV-0276)

Nothing is accepted and no decision is reworded here.

### Code paths and their change between OLD and NEW

`git diff --stat OLD NEW -- <paths>` is **empty** for: `contracts/governance/history_continuity.py`, `applications/_shared/history_continuity_composition.py`, `runtime/governance/local_history_continuity.py`, `offline_history_continuity.py`, `continuity_providers/` (all under `intergrax/`), `applications/governed_contractor_application/host/`, `intergrax/llm_adapters/`, `tests/qualification/prod_q/`, `tests/unit/runtime/middleware/`, `tests/unit/architecture/test_rw_gates_production_only_bypass.py`, `scripts/qualification/pis_create_provenance_inventory.py`.

Adjacent code that did change and that no residual section names:

- `applications/governed_contractor_application/serving/fastapi_router.py:117`: caller metadata of the HTTP run request now passes `refuse_untrusted_caller_metadata(body.metadata or {})` (previously `dict(body.metadata or {})`).
- `intergrax/queueing/` (broker worker base, document-store task queue, Kafka consumer, producer, delivery and worker, task index, worker execution). Whether these bear on the D-0296 timeout, shutdown and recovery part was not examined.

### EDER-D-0364

The text still describes the code at NEW. Read at NEW: `history_continuity.py:193` `HistoryContinuityActivationPolicy`, `:234`, `:291`, `:376`, `:395`, `:425`; `history_continuity_composition.py:44` `compose_history_continuity_authority`, docstring "does not call the CREATE dispatch gate"; no other call of it in product code; no `history_continuity` or `HistoryContinuity` under the governed contractor `host/`; `provider_invocation_lifecycle.py:146` `GovernedProviderInvocationDispatchGate`, `:162-164` `EQUIVALENT_NOOP` and `provider_invocation_intent_already_recorded_dispatch_not_admitted`; `orchestrator.py:957`. The three `test_nt_prd_08_2_*` tests are at lines 194, 218 and 236 (not run here). Register row unchanged.

### EDER-D-0296

The code statements of section 2 still match: `external_operation_seams.py:20,26` `supports_native_cancel=False` (Ollama, Bedrock); `aws_bedrock/cancellation.py:4` "stream abort only", `:28` `transport_closed()`; `ollama/cancellation.py:25` "Local HTTP stream close only; no process kill."; the IG-F01 test docstring line 9 "No live provider, no duplicate-POST idempotency (not in scope)" and `:111-112`. The Bedrock flag `supports_remote_termination=True` (`external_operation_seams.py:28`), named by the previous review, is still there.

**The text about decisions and acceptance does not match the repository at NEW** (`register_rows.txt`):

- Sections 0 and 5 of the record say no Operator decision covers D-0296 and a ruling is outstanding. OD-AF-47 ruling 6 (`OD-AF-47-...md:27`, row at `:100`) lists D-0296 "accepted as an explicit limitation with a return condition".
- `register.jsonl` line 535 changed two fields between OLD and NEW: `operator_ruling_ref` now cites OD-AF-47, and `residual_risk` now names the five unproven parts and the IG-F01 boundary. `disposition` stays `EXCEPTION_ACCEPTED`. `exception_scope_ref` still carries the text about IMPL-01, R7-Q and history continuity that the previous review called mismatched.
- The deferred findings register already records this mismatch as DF-134.

### EDER-D-0344

The text still describes the repository for what was checked: the continuity adapters and activation policy are unchanged; the direction decision file and the cancellation inventory are unchanged; line 46 of the decision file still reads "OD-D03-A-03 through OD-D03-A-08 are not ratified" and 09/10 "receive no disposition"; the `OD-D03-A-0x` phrases of the checklist are identical at OLD and NEW. The roadmap changed one line between OLD and NEW (line 2256), outside the OD-01 class row (`:2238`) and parent row (`:2237`). Register row unchanged. The non-author confirmation of the previous review was not repeated.

## F. Environment manifest of these runs (EV-0264)

See `environment.txt`.

| Item | Value |
|---|---|
| OS | Microsoft Windows 11 Home, 10.0.26300, build 26300, 64-bit |
| CPython | 3.12.11 |
| uv | 0.13.4 (7456b60bc 2026-10-20) |
| `uv.lock` sha256 | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541` (working file and the blob at NEW) |
| `git rev-parse HEAD` | `a804d6593af265adb1da876f7bfa9343d6b3f91d` |
| `git status --porcelain` | no tracked change; only this record's untracked outputs |

The virtual environment was created in the worktree by `uv run` / `uv sync` from the lock. One test process ran at a time, without xdist.

## Not done

- No PASS, acceptance or row judgement: outside this item.
- CONFIG-X counters and attribution of the added COMPAT-X ids: not part of the previous counter review's method (section C).
- Re-run of the nine nodes of the previous residual acceptance review and of the NT-WB pins: outside the tests this item names.
- `igx_goal test-claim` / `test-record`: no goal id was given to this producer; no run was recorded in a goal.
- Publication edits: LF endings; the local checkout path is replaced by `<repo>`; JUnit `hostname` is `redacted`; scripts carry a `.txt` suffix.
