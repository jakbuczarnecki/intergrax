# Adaptive Harness publication package - independent post-freeze review, round 2

**Verdict: `PASS`** - no BLOCKER and no MAJOR finding is open. Seven new MINOR findings, and five MINOR findings of round 1, remain open.

| Item | Value |
| -- | -- |
| Reviewer role | `independent-quality-auditor` |
| Session | `local_b043ae53-6775-4dfe-9eb6-e6e577334868` (transcript `a817dca2-ba66-4c62-8d00-0fbf850b355f`, worktree `ahe-pub-audit-46c2e7`) |
| Started by | `local_735061ad-3ee7-45fb-8032-bd44364bc6b1`, the campaign orchestrator |
| Date | 2027-01-02 (checks run on 2027-01-01 and 2027-01-02) |
| Specification | `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`, section 1.8b phase C |
| **Audited SHA** | `c599277e982c94a8bd885cd4385eba4e3d45ed73` (`refs/heads/ahe-publication-package-r2`) |
| Compared against | `development` `8bc5728e1caf56bc30034f9d2b6da116d8e67add`, fully contained in the audited SHA |
| Freeze baseline G2 | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Round 1 | `311b08fba3b7330bb5ef2d3c9eaad6132092c580`, verdict `FAIL`; report SHA-256 `29519167e02977db6348ca8e44e7b38bb1ab0a78fad2d5b841e47c7a98afd312`, kept unchanged as a failed record |
| Exception reviewed | `HPX-0001`, 119 held paths, class C |

**Nature of this review.** The reviewer is an automated AI agent in a separate session. It is not a human and not an external organisation. It implemented nothing in the package and changed nothing in the repository. It was started by the session that wants the package published; that session supplied claims and pointers, which were treated as claims to check. This is separation of sessions, not organisational independence.

Path shorthand: `ADS/` = `intergrax/runtime/adaptive/agent_design_search/`, `ARA/` = `intergrax/runtime/adaptive/`, `QUAL/` = `docs/project/maintainers/qualification/`.

## 1. Scope and method

- Read: the delta `311b08fba3..c599277e98` (41 commits) where it touches product code, gates, the freeze record or the package documents; the recertification record with its raw logs; the changes between all tested SHAs.
- Executed: the repairs of round 1, partly against the real old code; the main test families at the audited SHA; the held-path guard.
- Carried from round 1, because the code concerned did not change or its change was reviewed in the delta: the path classification (C 79, A 26, B 14, later corrected for rows 80, 85 and 86), the finding that there is no second Execution, Memory, Governance, Budget or Intelligence authority, the security review of stores and exports, the promotion, canary and rollback flow, and 140 passed retry, tracing, plugin and diagnostics gate tests at `311b08fba3`.

## 2. Findings of round 1

| Id | Round 1 | State | Basis |
| -- | -- | -- | -- |
| B-1 | BLOCKER: recertification not performed | **Closed** | Section 4 |
| M-1 | MAJOR: Memory rollback fails open | **Closed** | Executed with the real code of `fb1c4a0d09` on a migrated database: old code sees no grant and no record, and publishing is denied to everybody. Rolling forward again keeps revocations. It now fails closed |
| M-2 | MAJOR: `TrustedExperiencePort` has no contract version | **Closed** | `TRUSTED_EXPERIENCE_PORT_CONTRACT_VERSION = "trusted_experience_port.v2"`, declared breaking and class C |
| M-3 | MAJOR: strategy model calls can go uncounted | **Closed** | Executed. W1: a strategy that raises after 2000 tokens has them recorded. W2: a proposal of 25000 tokens is refused before dispatch; a small one is reserved and recorded. W1 still records after the call without reserving first; this is disclosed |
| N-1 | Incomplete "not unchanged" section | **Closed** | `QUAL/ARCHITECTURE_REOPEN_AHE.md` |
| N-2 | `HarnessOutcomeSignal.workspace_id` without a schema version change | **Open, disclosed** | Rows 80, 85 and 86 are now C. Effect on rollback: R2-1 |
| N-3 | `exec_<digest>` id outside the Execution owner | **Open, disclosed** | "Known limitations" |
| N-4 | Shadow trusts the declared `side_effects` | **Open, disclosed** | "Known limitations" |
| N-5 | `apply` for PRODUCTION does not require CANARY | **Closed** | `ARA/promotion_authority.py` now requires CANARY or ACTIVE |
| N-6 | `restore` tenant-wide without an operation id | **Open, disclosed** | "Known limitations" |
| N-7 | In-memory `status_of` without a permission check | **Closed** | `status_of(..., caller_id)` requires READ |
| N-8 | Undeclared model callers are not detected | **Open, disclosed** | "Known limitations" |
| N-9 | 27 pyright errors without an exception record | **Closed by exception** | Recorded under the Operator's delegation; the record says the Operator did not review it. My rerun: 27 errors, none new |
| N-10 | Guard matrix names a missing test file | **Pre-existing** | Not caused by this package, disclosed |

## 3. New findings

BLOCKER: none. MAJOR: none.

### MINOR

**R2-1. Rolled-back code cannot list adaptive signals.** As soon as one signal written by the new code is in the result window, `list_signals` of the old code raises `ValidationError` (`workspace_id` is an extra field), even when the value is `None`. Executed with the code of `fb1c4a0d09`. Readers affected: `adaptation_scheduler`, `verification_loop`, `l4_runtime_evidence`, `trace_sequence_reader` and the debug router. The failure is loud, no data is lost, and new code reads old and new rows. The package discloses the limit as "not tested"; it is now tested and real. A code rollback needs a plan for these rows.

**R2-2. Loosened comparison tolerances are not refused on the production path.** `EvalThresholds` also carries `cost_latency_regression_ratio` and `rate_regression_tolerance` (`intergrax/contracts/evaluation_contracts.py:457-458`). Production composition, promotion evidence and shadow refuse only a lowered golden floor (`ADS/search_controller.py:438`, `ADS/w2_settings.py:127`, `ADS/promotion_evidence.py:94`, `ADS/promotion_shadow.py:226`). A host that sets a tolerance can therefore have a candidate selected although it regressed in cost or latency within that tolerance. Failed ordinary scenarios are still caught, because every golden, negative and adversarial rate must be 1.0. The defaults are 0.0, the values are sealed in the evidence, and only the W7 measurement host sets one (0.20). The reopen record does not mention it. This already existed in round 1 and I missed it there. Refuse it, or make it an explicit condition, before any production activation.

**R2-3. No equivalence record for the gate verdicts.** W2-CERT, AHE-G3, AHE-G5 and the isolation verdict were given at `8fb79b51f5b16b7196dc2535acaa848036e61152`. Product code under `ADS/` and the Memory store changed after that. No document says, per verdict, which evidence still holds, although section 1.8a rule 2 and section 1.8b phase B ask for it. The recertification record says plainly that it does not carry those results, so no false claim is made. I reviewed the later changes and the affected test families pass at the audited SHA. This must be settled before W7-PIN; until then nobody may cite those verdicts as verdicts on the published code.

**R2-4. `passed` below a golden floor of 1.0 does not set safety scenarios apart.** With a lower floor, a failed golden scenario tagged as safety can still leave `passed` true. The selection filter (`d67c381c31`) does disqualify such a candidate. The gap reaches only laboratory readers (`ADS/composition.py`, `resource_economics.py`). Disclosed.

**R2-5. Usage accounting can hide the provider's error.** After a sibling call times out, the adapter raises `ExecutionBudgetReservationError` instead of the original error, which stays in `__context__`. The adapter code is not changed by this package, and consumption fails closed. Disclosed as an open product limit.

**R2-6. Static logs are not where the record points.** The logs for ruff check, ruff format, pyright and manifest drift are not in the stated directories, and no log names the commit it ran on. I reran ruff and pyright with the same outcome. I did not rerun manifest drift, which the record treats as informational.

**R2-7. Stale sentence.** `QUAL/ARCHITECTURE_REOPEN_AHE.md:332` still lists "PENDING rows of the recertification record" as open. There are none.

## 4. Judgements requested

**Recertification and carried evidence.** Sound. The record cites 34 distinct log digests. 30 were found, each with exactly the claimed outcome; the other 4 are R2-6. I checked each step between the tested SHAs:

| Step | Content |
| -- | -- |
| `13ff5c588e` to `61c701c2c0` | only `compat_x` tests, a fixture and a document |
| `61c701c2c0` to `2ccd753c18` | no runtime code; documents, W7 measurement scripts, tests of other areas |
| `2ccd753c18` to `5a1ab08821` | five comment lines in `ARA/contracts.py`; two governance tests, one conftest line, agent documents |
| `5a1ab08821` to `76fed0a3a0` | the recertification record and the freeze record (blob id of one comment-only change) |
| `76fed0a3a0` to `c599277e98` | one document |

My own runs at the audited SHA cover the largest families again (section 5). The one failing frozen gate, `test_npsc5f_final_head_matches_origin_development`, requires HEAD to equal `origin/development`. No unmerged branch can satisfy it outside CI. It is counted as a failure, not hidden, and says nothing about the product. It should pass on `development` after the merge.

**Exception against approval.** The exception does not exceed the approval. I computed the held difference from G2 myself: 119 paths, the same 119 in `HPX-0001` and in the reopen record, with no missing path, no extra path and no blob mismatch. OD-AHE-01 approves one exception for these 119 paths, makes the merge depend on a positive independent audit, allows one correction round, and keeps production activation prohibited.

**Three files folded into listed files (`69be8fbebc`).** Legitimate, not a way round the gate. The approval covers a set of paths with bound contents, and that set did not grow. The code is W7 measurement tooling, moved without a behaviour change, disclosed, and tested again. The listed files did grow in content, so the same step for product code would need a new look.

**Policy gate test.** `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` is not weaker; it follows the new phase and checks the committed exception. The package changes nothing in `scripts/governance`, `governance` or `.github` against `development`. The policy documents change only in the G2 SHA and the phase name.

**Golden floor.** Acceptable for laboratory use. The default is 1.0. Production mode in W1 and W2, promotion evidence and shadow each refuse a lower value. Below 1.0 the selection filter tolerates only failed deterministic rules on ordinary golden scenarios; safety, negative and adversarial failures still disqualify. A stored shadow run is returned without a new floor check, but it can only have been created after that check, and promotion checks the evidence again. The value 0.0 was chosen after a probe result was known. This is disclosed, and no W7 result exists yet. Any W7 report must state that a floor of 0.0 was used and when it was chosen.

**Trusted-experience schema v2, tenant registry, `compat_x`.** The migration is one idempotent transaction and its rollback fails closed (M-1). The registry step from 907 to 908 is `AdasDataAuthorization.tenant_id`, correctly classified as tenant-scoped. The `compat_x` re-pins of this round are line movement only.

**Missing review file.** Its absence is the only reason for both red results. The guard exits 1 with 119 of 119 paths uncovered. With this file added to the head tree in memory only, it exits 0 with none uncovered. The policy gate test fails in one test, whose message names this missing file.

**Gate G4 and phase B.** W4-04 and AHE-G4 stand as `FAIL`. I ran the W4-04 comparison again at the audited SHA: effect 0.06875, interval 0.0231 to 0.1144, one regression, reading `no_effect_shown`. The failure therefore still describes the current code. Publication is nevertheless permissible:

- Phase B requires that the gates have their verdicts. They do; it does not require each to be a pass.
- Phase B requires that no mandatory finding is open. The one mandatory finding, W4-04, was closed by the Operator's recorded deviation ("I accept, with A", `QUAL/AHE_CONSOLIDATED_GATE_DECISION_RECORD.md`), which the R2 qualification report itself names as a valid way to close it.
- That decision was taken after the result was known, against the recommendation of the reviewer of that time. It is bound to `8fb79b51f5` and laboratory scope, and is no precedent for W7. It does not turn the FAIL into a pass.
- I found no place where the package presents G4 as passed. Any text on the publication must keep it that way.

This verdict does not decide closure of the program, AHE-G6, W7, W8 or any qualification status.

## 5. What was run

Python 3.12, one pytest process at a time, no `-n`, no paid model calls, all at `c599277e98`. Tests used `uv run --offline --no-sync --with langchain-core==1.3.3 pytest <paths>`.

| Check | Result |
| -- | -- |
| Repairs: Memory rollback, audit repairs, golden floor selection, em dash ratchet | 47 passed |
| `tests/unit/memory` | 849 passed, 1 skipped |
| `tests/unit/runtime/adaptive` and `tests/unit/runtime/execution/budget` | 2505 passed |
| W7 and W8 tooling, 4 files in `tests/unit/qualification` | 123 passed |
| `tests/qualification/tenant_x` | 243 passed |
| `compat_x`, the 3 re-pinned files | 57 passed |
| `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | 63 passed, 1 failed (missing review file) |
| Held-path guard | exit 1, 119 of 119 uncovered; exit 0 with the review file simulated |
| `ruff check` and `ruff format --check`, 229 changed Python files | pass |
| `pyright`, 94 changed product files | 27 errors, none new against round 1 or the base (36) |
| Tier imports: `intergrax` to `agents` or `applications`, `agents` to `applications` | none |
| Secret patterns in added lines, W7 datasets excluded | none found |
| Rollback of Memory and of adaptive signals with the code of `fb1c4a0d09` | M-1 closed; R2-1 |
| `python -m scripts.qualification.ahe_w4` | same design digest as the record, W4-04 still not met |

## 6. What was not checked

- Full CI, and any run on Linux.
- The EBH-7 identity tests, which stay red until the next freeze by the Operator's decision.
- The W7 dataset files. The package contains `acquisition.json` and `search.json`; under my rules I did not open them, so nothing here speaks about their content, including secrets or holdout leakage.
- Adaptive integration, `ebh_5`, `state_x`, full `compat_x` and the frozen gates were not rerun by me. I checked their logs and the equivalence of the code.
- Why the result digest of my W4-04 run differs from the recorded one. The design digest and the reading are the same.
- W7 and W8 measurement results; none exist.

## 7. Validity of this verdict

It stays valid if the only later changes are this file, added verbatim as `QUAL/AHE_POST_FREEZE_INDEPENDENT_REVIEW.md`, and at most a conflict-free merge of `development` that touches no held path, no file of this package and no input of the test families listed here or in the recertification record. After that commit, the guard must exit 0 and the policy gate test must pass completely at the final head.

It is void after any of these:

- a change to a held path, to a blob id or to an entry of `HPX-0001`;
- a change of substance to the approval, the reopen record or the recertification record;
- a change to a gate, a guard or a test named here;
- a merge of `development` with conflicts in package files, or one that changes relevant inputs;
- publication by squash or rebase. The qualification SHA must remain an ancestor of `development`.

This report approves no merge by itself and grants no exception. Production activation stays prohibited.

**Verdict: `PASS`. Open BLOCKER: none. Open MAJOR: none. Open MINOR: N-2, N-3, N-4, N-6, N-8, R2-1 to R2-7. N-10 is pre-existing.**
