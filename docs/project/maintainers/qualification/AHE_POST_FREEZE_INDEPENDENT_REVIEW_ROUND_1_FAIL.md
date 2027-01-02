# Adaptive Harness publication package - independent post-freeze review

**Verdict: `FAIL`** - 1 BLOCKER and 3 MAJOR findings are open.

| Item | Value |
| -- | -- |
| Reviewer role | `independent-quality-auditor` |
| Session | `local_b043ae53-6775-4dfe-9eb6-e6e577334868` (transcript `a817dca2-ba66-4c62-8d00-0fbf850b355f`, worktree `ahe-pub-audit-46c2e7`) |
| Started by | `local_735061ad-3ee7-45fb-8032-bd44364bc6b1`, the campaign orchestrator |
| Date | 2027-01-01 |
| Specification | `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`, section 1.8b phase C |
| Package head | `311b08fba3b7330bb5ef2d3c9eaad6132092c580` (`refs/heads/ahe-publication-package`) |
| Product surface | `84eb97fd6ff44c3de6291fbb99a7989d5df4d4ac` |
| Compared against | `development` `fb1c4a0d09b9fb1df0ab5ce72383dc5e877b3503` |
| Freeze baseline G2 | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |

**Nature of this review.** The reviewer is an automated AI agent in a separate session. It is not a human and not an external organisation. It implemented nothing in the package and changed nothing in the repository. It was started by the session that wants the package published; that session did not take part in the findings or the verdict. This is separation of sessions, not organisational independence.

Path shorthand: `ADS/` = `intergrax/runtime/adaptive/agent_design_search/`, `ARA/` = `intergrax/runtime/adaptive/`, `QUAL/` = `docs/project/maintainers/qualification/`.

## 1. Findings

### BLOCKER

**B-1. The required recertification has not been performed.**
`QUAL/AHE_POST_FREEZE_RECERTIFICATION.md:5` states "INCOMPLETE. Recertification has not been performed." The change is Class C. The guard matrix requires scoped or full recertification and all impacted gate families for that class. `QUAL/INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md:557` accepts a migration on a held path only through an exception record whose `recertification` file covers it. An `HPX-0001` that points to this file would pass the guard, which checks form only, without the evidence the guard stands for.

- None of the ten cited qualification results (u1 to t10) was taken at this head, by the document's own table. Two of them contain failures: u7 (11) and t9 (4).
- Runs reported later at `7a6aff3a83` (3023 passed) would be input-equivalent: I confirmed that `intergrax agents applications configs` are identical between `7a6aff3a83` and `84eb97fd6f`. I found no log or JUnit file for them, and the document itself does not count them (`:38`). They are not evidence today.
- Frozen-gate logs do exist at `84eb97fd6f` (section 3), so `:54` "None of these gates was run" is out of date. The gap is smaller than the document says, but still open.

*To close:* run or retrieve the missing suites (section 2, question 7), keep the logs, and replace the status with a record that names the tested SHA, commands and results.

### MAJOR

**M-1. Rolling back the product re-opens revoked Memory permissions. Demonstrated.**
`intergrax/memory/stores/sqlite_trusted_experience_store.py:177-184` adds permission columns to the existing grants table; `:225-233` revokes by setting a column to 0 and leaves the row. The old code ignores the columns and treats any row as a publish grant. I wrote a database with the new code and opened it with the code of `fb1c4a0d09`:

| Principal or record | New code | Old code, same database |
| -- | -- | -- |
| Principal with only `read` | publish denied | publish **allowed** |
| Principal whose `publish` was revoked | publish denied | publish **allowed** |
| Quarantined experience | not returned | **returned** |
| Principal without a grant row | publish denied | publish denied |
| `grant_publisher` | works | `OperationalError` (6 columns, 3 values) |

The rollback plan in `QUAL/ARCHITECTURE_REOPEN_AHE.md` (items 2 and 3) offers a revert of the merge, and says of this table only that it "must be checked" and was "not tested". It does advise a backup, but does not say that reverting without restoring it grants access. A Class C change must carry a rollback plan (governance `:556`).

*To close:* make old code refuse or not see the new grants (for example a new table), or make restoring the backup, or cleaning grants and quarantined records, a mandatory rollback step. Add a test.

**M-2. The incompatible `TrustedExperiencePort` change has no contract version.**
`intergrax/memory/contracts/trusted_experience.py:164-175` makes `caller_id` mandatory. Governance `:546` requires an explicit version for an evolved public contract. The reopen record admits this and leaves it as an "open item". It breaks external implementers and callers, so it must be settled before merge.

*To close:* add the version identifier and compatibility statement.

**M-3. Model calls made by a proposal strategy can go uncounted. Demonstrated in both searches.**
Specification H11 (`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md:86`) says proposal calls count against the aggregate budget and unknown consumption is never zero.

- **W1:** if the strategy makes a call and then raises, the exception branch (`ADS/search_controller.py:649-668`) returns before `_account_model_calls` at `:669`. In my run 500 tokens stayed undrained, the ledger showed 1500 tokens, and its verification still returned `True`. The same pattern exists on the base.
- **W2:** `_propose` (`ADS/w2_search.py:588-619`) neither reserves nor drains strategy calls, and the protocol (`:182-192`) cannot declare them. In my run the search completed and selected a candidate. One proposal call of 25000 tokens was missing; the ledger total was 1540 tokens. Six assessor calls in the same run were all recorded.
- The docstring of `ADS/model_call_accounting.py:3` claims strategy accounting is "shared by the W1 and W2 searches". For W2 that is not true.

*Mitigation:* every strategy shipped in the package is model-free, so I found no loss in current use. The finding concerns the supported extension point.

*To close:* account in the exception path of W1. In W2, reserve and record strategy calls, or refuse a strategy that declares model calls. Add tests for both.

### MINOR

| Id | Finding | Evidence |
| -- | -- | -- |
| N-1 | The "not unchanged" section is incomplete. Missing: allow-listed tenants always received the canary and now receive only the percentage; a workspace pointer now wins over the tenant pointer (only in the path table); Memory now screens, redacts, ranks and applies quality state whatever the adaptive setting; `VerificationCheckId` became `StrEnum`, which changes `str()` | `ARA/canary_traffic.py`; `ARA/profile_resolution.py:57-60`; `intergrax/memory/trusted_experience_service.py:63-83,219`; `ARA/verification_models.py:21` |
| N-2 | New optional public field `HarnessOutcomeSignal.workspace_id` without a schema version change (`1.0.0`). Rows 80, 85 and 86 are B; C is arguable, and ambiguity resolves to C | `ARA/contracts.py:16,79` |
| N-3 | An `exec_<digest>` identifier is derived outside the Execution owner. It labels an aggregate of scenario executions and starts nothing, but looks like a real execution id | `ADS/canonical_execution_adapter.py:220-223` |
| N-4 | Shadow refusal trusts the declared `side_effects` and covers only the canonical tool boundary. A tool that declares `False` untruthfully, or an effect outside the invoker, is not refused. Not stated in the reopen record | `intergrax/runtime/nexus/tools/invoker.py:555-563` |
| N-5 | `apply` for PRODUCTION does not itself require the version to be in CANARY; only the bridge does. Approval is still verified in `apply` | `ARA/promotion_authority.py:362-397`; `ADS/promotion_bridge.py:637-644` |
| N-6 | `restore` without a workspace pointer does a tenant-wide rollback and passes no operation id. The expected active version still guards it | `ARA/promotion_authority.py:501-503` |
| N-7 | `status_of` on the in-memory service has no permission check. It is not on the port | `intergrax/memory/trusted_experience_service.py:363` |
| N-8 | A component that makes model calls but declares neither accounting protocol is not detected | `ADS/model_call_accounting.py` |
| N-9 | Pyright reports 27 errors in 94 changed product files. None is new (36 at the base), but the gate is not green and no exception is recorded, which governance `:404` asks for | own run |
| N-10 | The gate matrix names a file that does not exist: `tests/unit/contracts/test_decision_contract_architecture_gates.py`. Pre-existing, not caused by this package | `QUAL/INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md`, family 3 |

### Observations

- `record_verification` overwrites an earlier verification, so a pass can replace a recorded failure (`ADS/promotion_journal.py:276`).
- There is no automatic rollback after the verification window has expired.
- A W2 purge keeps a composite row whose run cannot be read (documented in the code, `ADS/w2_store.py`, `purge_scope`). I did not check whether the purge report tells the operator.

## 2. Answers to the questions

**1. Classification.** Complete. Between G2 and the head 537 paths changed, 119 of them held; they match the table and the draft exactly (C 79, A 26, B 14), with no blob mismatch. All 26 A rows are plausible; the A modules are new files without a public contract version or ownership role. The B rows are plausible except the arguable 80, 85 and 86 (N-2). Row 114 (`scripts/qualification/ahe_w8/__main__.py`) adds command verbs, which is more than described, but stays harness code. The record-level class C is right, so no row changes the required process.

**2. Ownership.** No competing Execution, Memory, Governance, Budget or Intelligence mechanism and no second approval authority found. The former ADAS approval store was removed in favour of Governance approvals. Tier import boundaries hold. The one identity remark is N-3.

**3. Memory.** All in-repository callers pass `caller_id`. Access is fail-closed: a blank caller is refused and writes re-check the grant in the same transaction (`sqlite_trusted_experience_store.py:235-253`). Queries are keyed by tenant and workspace; I found no cross-tenant path. The forward migration is one idempotent transaction, safe if interrupted; old rows keep publish and get no read or administer. Going back is not safe (M-1), and the contract is unversioned (M-2).

**4. Promotion, rollback, shadow, canary.** I found no path by which a candidate reaches production configuration without a durable Governance approval and committed SHADOW and CANARY stages (`ADS/promotion_bridge.py:595-615`; `ARA/promotion_authority.py:326-397`). Partial failure is handled by a journal with one operation per effect slot and resume. Canary authorization fails closed. Shadow refuses declared side effects before the tool runs, with the limit in N-4.

**5. Defaults.** Not every change is stated (N-1). The record is otherwise honest: it says itself that "defaults keep the old behaviour" is false.

**6. Budget.** Yes, a call can go uncounted, in the two strategy cases of M-3. Arms and W2 assessor and comparator calls are reserved before dispatch and fail closed on unknown or failed reservations. W1 assessor calls are recorded after dispatch, not reserved. The price table digest matches its pin.

**7. Recertification.** The document is honest about its gaps and claims no result it lacks; it is stale only about the gate runs. I agree that families 4, 9, 11, 17 and 18 are not impacted: no changed file belongs to those owners. I also ran their main files (section 3).

| Needed before merge | Can wait until the next freeze |
| -- | -- |
| Retained results at the final product SHA, or input-equivalent: ADAS unit, other adaptive unit, full Memory, full budget, adaptive integration, W7 harness, `compat_x`, `state_x`, `tenant_x`, `ebh_5` | EBH-7 executable identity (2 red, accepted by the Operator) |
| Impacted gate families recorded in the recertification document, including the one failure and its cause | Regenerated `layer_manifest.json` |
| M-1, M-2 and M-3 closed, with tests | W7 and W8 measurements |
| Static-quality exception or baseline (N-9) | Production activation (stays prohibited) |
| Operator approval file, `POST_FREEZE` phase, final `HPX-0001`, held-path guard green at the final head | Freeze record update |

W4-04 and gate G4 stand as FAIL. The package does not claim otherwise. Publishing must not be worded as if G4 passed. Specification section 1.8b phase B also says "no mandatory finding is open"; the orchestrator must show how this FAIL meets that condition.

**8. Security.** No secret found in the diff. SQL uses bound parameters; column names come from fixed maps. No pickle, unsafe YAML, `eval` or shell use found in the new stores and exports. Export and purge need an issued, scope-bound authorization, and the action is audited first. The W2 static gate now rejects secret-like values before echoing them. No finding beyond M-1.

## 3. What was run

All tests on Python 3.12.11, one pytest process at a time, no `-n`, no model calls, at `311b08fba3`.

| Check | Result |
| -- | -- |
| SHAs, ancestry; `84eb97fd6f..311b08fba3` contains only the two documents | confirmed |
| Memory, 4 files | 198 passed |
| Budget, 4 files | 99 passed |
| Promotion, shadow, canary, isolation, 5 files | 54 passed |
| Remaining W5 and W6, 17 files | 511 passed |
| Retry, tracing, plugin, diagnostics gates, 8 files | 140 passed |
| **Sum of the batches** (a file may occur in two) | **1002 passed, 0 failed** |
| Held-path guard | 119 changed, 119 without an exception: blocked, as expected in `FREEZE_HOLD` |
| `ruff check`, `ruff format --check`, 224 files | pass |
| Pyright, 94 product files | 27 errors, none new |
| Old code on a migrated Memory database | fails open (M-1) |
| W1 strategy that raises after a call; W2 strategy with a call | uncounted (M-3) |

These targeted runs settle specific doubts. They do not replace the recertification.

**Gate logs of the implementing side** (`.tmp/session/ahe/gates/`, at `84eb97fd6f`, checked by me, not repeated): architecture 163 passed and 1 failed, inference 14, binding 3, policy 64. The failure is `test_npsc5f_final_head_matches_origin_development`, which compares the checkout with `origin/development`. It cannot pass on an unmerged branch and says nothing about the product.

## 4. What was read

Both package documents, the draft record, the policy, the record format and the guard matrix; the Memory port, service, SQLite store and quality module with all callers; promotion authority, bridge, journal, shadow, canary and rollback monitor; W1 and W2 search accounting, aggregate accounting and owner adapters; root execution port and tool invoker changes; export, retention, authorization, archive, selection-report and W2 stores; the static gate; the A and B rows of the table.

## 5. Not examined

- The 261 changed files were not all read line by line. C rows outside the areas above were checked by diff, pattern scan and imports only.
- Full ADAS, adaptive, Memory and budget suites, integration suites and full CI were not run.
- Test and script code was not type-checked.
- Nothing belonging to the W7 dataset custodian, and no holdout data, was opened. W7 and W8 results were not assessed.
- Multi-process and load behaviour, and production hosts, were not tested.
- `origin/development` had moved to `d500e99030` (one commit, documents only) when checked. Later commits are not covered.

## 6. Impact statements

- **Architecture:** Class C. No second owner or authority found; one incompatible public contract (M-2).
- **Baseline:** 119 held paths change. G2 stays as it is. Without an accepted exception record the merge is blocked, and correctly so.

## 7. Verdict

**`FAIL`**

Open: **B-1**, **M-1**, **M-2**, **M-3**.

The Operator's condition for option A, a positive independent audit, is **not met** at `311b08fba3`. The promotion, isolation and access-control design held up in this review. The open points are bounded and can be corrected. A re-review can be limited to the corrected delta and the completed recertification record, provided the rest of the product surface is unchanged.
