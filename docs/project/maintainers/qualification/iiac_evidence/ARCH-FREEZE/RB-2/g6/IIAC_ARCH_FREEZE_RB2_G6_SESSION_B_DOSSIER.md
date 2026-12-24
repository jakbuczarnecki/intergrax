# IIAC ARCH-FREEZE RB-2 G6 Session B - Independent Audit Dossier (`stage_id=IIAC-GOV-1`)

| Field | Value |
|---|---|
| Role | Independent IIAC Auditor, Session B (not implementer, certifier, activation delegate, PT-Q02 auditor or G2 pin delegate) |
| auditor_session_id | `aed9407bdd783b333` |
| Mandate | AFS-W7-05 (item AFS-W7-05-P14, preparation of AFS-W4-02), RB-2 round g6 |
| Audited commit | `ac333eac83a428f0db1f986fe63234cfb826320f` (branch `afs-w7-05-g2-package`, PR #2299; audit branch `afs-rb2-g6-session-b`): G2 candidate (pin by the delegate under OD-AF-51 pending at audit time). Delta round 2026-12-24 (section 8); supersedes the binding to `3369b19d159fece383f96c6abb856ae0f4045bf8` |
| Audited tree | `0d24673a8c6912150763e363e8e57d82e831c000` |
| Previous audited G (RB-2 at G5) | `a07699795568a1778e1e7a49528eaccc4d3ee721` |
| Policy | `IIAC-2026-11-05.1` |
| Verdict | **PASS** (two INFO findings) |

Sections 1 to 7 are the first round, made at `3369b19d159fece383f96c6abb856ae0f4045bf8` (2026-12-23). Section 8 states what of them holds at `ac333eac83a428f0db1f986fe63234cfb826320f`; where they differ, section 8 prevails.

## 1. Authority

Read-only audit in an own worktree. No tracked file modified, nothing committed or pushed; the only new files are these artifacts (untracked) and logs under `.tmp/`. `G5` is an ancestor of the audited commit. The candidate differs from the earlier candidate `2e641faa1053aaf5a9188a6c85e341e14a562ec0` in five documentation files only (verified by `git diff --name-only`).

## 2. Scope

`git diff --stat G5 G2C` over the held paths: 146 files, +4349/-1088 (intergrax 105, applications 34, agents 1, scripts 5, pyproject.toml). These numbers equal the earlier read-only count named in the brief. 68 non-merge commits on the held paths, all placed in the areas of section 3. The diffs were read; merge commits carry one conflict resolution (`6ee2af305b`, an import merge, benign). The file list is in `audit_scope.json`. One rename (recovery fulfillment composition, `autonomous_work` to `runtime/execution`) is listed by its new path.

## 3. Product paths (G5..G2C), by area

Test coverage is stated from the delta's test changes (240 files under `tests/`, +12198/-2663, no test file deleted). Those product tests were **not executed** by this audit; the matrix of section 6 covers the IIAC governance tests only. Commits that change no file under `tests/` were not traced to older tests one by one.

### 3.1 Runtime-owned task state and caller metadata (INV-27)

`0babbcf607`, `858144cf4c`, `db0e0139f4`, `5f15ef377e`, `158f400850`. Caller ingresses now read metadata one way (`refuse_untrusted_caller_metadata` / `caller_metadata_mapping`), refuse host-owned execution keys and non-object shapes, and answer refused claims with 422 (legal router: 400). Tightening; no ingress found that bypasses it. All five carry test changes.

### 3.2 Human approval and continuation

`49a28d035e`, `ee936c2aa9`, `6750c54641`, `fcf6743849`, `7f1bb9865c`, `18ff416da5`, `e52681cd7a`, `8f22371805`, `f89abcaa30`, `1f03bf8adc`. Expired, early and repeated answers are refused; every answer to a paused task is resolved canonically with one compare-and-swap. `18ff416da5` lets the same approver repeat the same verdict only while the run lifecycle has not moved. `8f22371805` scopes the continuation id to tenant and task (hash form). Upgrade compatibility was checked: a canonically established pause stores its correlation on the human request (`project_continuation`), so its stored id is used; a lookup miss fails closed. No control weakened. All but `f89abcaa30` (annotation) carry test changes.

### 3.3 Tenant and identity binding, sandbox

`22b82d37a6`, `a0c0f4f2a9`, `1061459aa1`, `88d3b89810`, `012401bcf7`, `163e2082c8`, `48ecb35ffa`, `58d0df9895`, `7e32996249`. `/runs` and agent run identity derive from the authenticated, typed request; unscoped delivery ledger refused (403) to tenant callers; sandbox sessions keyed and checked by exact tenant (fail closed); `RuntimeToolInvoker` overwrites the run tenant from state; shadow workspaces and lab runs tenant scoped. The `CraftTestRunner` fallback without a passed sandbox is not reached by the only production caller, which resolves ownership first. The lab tenant gate applies only on execute and only when `LAB_SANDBOX_TENANT_ID` is set (documented; blank value refused). Tightening; all carry test changes.

### 3.4 Queueing, Kafka, idempotency, document store

`500d5c24fd`, `b5d07fabfb`, `b54d2562f4`, `1ebfa861df`, `ec7d72081f`, `5508b7b932`, `3985a4325c`, `9a172b9a79`, `271cecef4c`. Offsets are committed only after a recorded terminal outcome (documented exception: undecodable or task-less message); one idempotency key binds one task; unreadable ledger or index gives a typed error or hold; a broker-rejected publish fails; document-store partition batches stay atomic. A rejected message is logged and dropped by design. No control weakened; all carry test changes. The pickle decoding of ledger blobs predates the delta.

### 3.5 Retrieval trust

`0464b3c4b3`, `10876e4769`, `52590f4fe3`, `912dd14fa1`. Trust is read only from the explicit `source_trust_score` signal, never from a relevance score; typed seam and host hook for scaffolded agents. See finding F-G6-01. Test changes present.

### 3.6 Applications, composition, CLI and other

`14a9e07a47`, `25c0df5c58`, `57a4b66a21`, `5dc24fd828`, `06387df5d6`, `3d3d75d1a2`, `a22387f89a`, `10e92d61c2`, `4a99d142f3`, `fc44932d4a`, `4bad16023d`, `f29167ef62`, `6659cfc744`, `74337db7a2`, `0dfd0aec2a`, `1876b8c4f9`, `7108a1c598`, `09a25096ed`, `273621a996`, `922904d930`, `3715e736fe`, `19419ef153`, `d61a2f21e1`. Legal skills offered only with their tools; LKW indexing governance moved into `intergrax/applications/_shared` with the same content checks; product catalog import allowlisted to repository application modules (fail closed); immutable read models; websearch title control characters removed; scaffold, typing, import and test changes. `parity.py` records `BEFORE_LLM_INFERENCE` as not wired (an honest downgrade; the input guardrail still runs at context build). No control weakened.

### 3.7 Documentation-only commits

`5aaa4f56b7`, `8600a0faf0`, `d7cddf98da`, `d2f7145207`. State, among others, that the Legal, Research and LKW hosts are refused at acceptance (OD-AF-49 limitation). No code effect.

### 3.8 Boundaries, secrets, IIAC authority

No import from `agents/` or `applications/` in `intergrax/` (the only textual hits, a usage document and a docstring example, are unchanged); no `agents/` import from `applications/`. A pattern scan of added lines for keys and hard-coded secrets found nothing. IIAC verifiers and `held_paths.py` neither import nor path-reference product code (grep, no match). No IIAC authority impact.

## 4. Scripts, .github, build files

`02590d40a9` (checklist status vocabulary in the traceability verifier; new read-only `arch_freeze_counters.py` and `arch_freeze_ladder_check.py`): the vocabulary follows the checklist and is stricter; the two new scripts are not wired into a gate or CI; the ladder check runs only `git merge-base --is-ancestor`. `12a4042867`, `e3f3b16b2f` (changed-since impact map, `impact_map.py`): additive mappings and FULL-impact prefixes; the JSON was compared by diff reading and search, **not** by a structural comparison, so the absence of a removed mapping is inferred. `782fe98ff8` (`obs_lifecycle.py`): keeps state changes that read the same clock instant; test added. `10876e4769` covers `check_rag_catalog_poisoning_defense.py`.

`.github` and `uv.lock`: unchanged. `pyproject.toml`: one added pytest marker (`cuda`).

**No IIAC governance file changed**: `scripts/governance/iiac_*.py`, `verify_iiac_*.py`, `held_paths.py`, `iiac_activation_gate.py`; no changed script is in `MATERIAL_GOVERNANCE_PATHS`.

Tests in the delta add two skips: a live Redis test that skips without a local server, and a restructured skip that now fails in certifying mode. Neither removes an existing assertion path.

## 5. Findings

| Id | Severity | Condition | Finding |
|---|---|---|---|
| F-G6-01 | INFO | Retrieval poisoning defence (PDC-D2-R008, PDC-D6-R014) | No shipped ingest path sets `source_trust_score`, so on the default path chunks get a review warning and nothing is quarantined. Documented as an accepted limitation (OD-AF-49) with a return condition: `SECURITY_ARCHITECTURE_D1_D8.md` line 62; code `retrieval_result.py:16-23`, `retrieval_security.py:63-69`. |

0 BLOCKER, 0 CRITICAL, 0 MAJOR, 0 MINOR, 1 INFO.

## 6. Test matrix

See `test_matrix.txt`. (a) exit 0, 117 passed, 1 skipped (symlink creation unavailable), 750.91s. (b) exit 0, 82 passed, 284.79s. `verify_iiac_policy_activation`: exit 0, `IN_FORCE_PRODUCT_NOT_CERTIFIED` with 141 product paths since G5. This is the expected state: the activation record still binds G5, and the 141 paths are the 140 product files of this delta plus the old path of the one rename. This round moves no pin.

## 7. Limits and not verifiable

- `process_enforced` assurance level.
- Sets no ARCH-FREEZE ladder rung, activates nothing, writes no Operator decision.
- The G2 candidate pin by the delegate under OD-AF-51 was pending at audit time.
- Candidate-stage CI was still running; its result is not part of this audit.
- Product tests of the delta were not run here.
- Commits carry no session ids, so the mapping of commits to implementer sessions cannot be verified.
- The impact-map comparison is inferred (section 4). A read hook refused one scripted comparison: `PreToolUse:Bash hook error: cat of changed_since_impact_map.v1.json (280741 bytes) is too large. Use Read with offset/limit.`

## 8. Delta round 2026-12-24 (AFS-W7-05-P61)

### 8.1 Why

The candidate `3369b19d159fece383f96c6abb856ae0f4045bf8` is void. The independent PT-Q02 audit rated a mandatory item violated there (D-01: the merge guard function `_debt_ruled` took an old Operator ruling citation for a new one), as reported to this auditor by the coordinator. `scripts/governance/agent_merge.py` did not change between `G5` and `3369b19d159fece383f96c6abb856ae0f4045bf8`, so it was outside the first round's write set and the first round did not assess it.

### 8.2 Delta `3369b19d..ac333eac`

Six commits, 15 files, +517/-217. Three pin and record commits under `docs/` (`e2981445b6`, `d6aac8f244`, `e26b3782ac`) and three repair commits (`212fe74d52`, `afa2dc63fd`, `ac333eac83`). Held paths: `scripts/governance/agent_merge.py` only (+30/-5). Tests: `tests/unit/governance/test_publication_contract.py` only (+48).

### 8.3 The repair

A citation in `acceptance_record` or `operator_ruling_ref` now counts as new only when no string anywhere in the prior row (nested lists, dictionary keys and values included) holds it. Citations are compared after case folding and path normalisation (`./`, `//`, leading `../` or `/`). By code reading, every value the new function accepts was also accepted by the old one, so the change only narrows the elevated route and loosens nothing. The added tests cover the respelled, copied, moved and nested old citations and keep a genuinely new citation elevated; `test_publication_contract.py`: 302 passed at `ac333eac`. The repair does what it claims. Residual limit: finding F-G6-02.

IIAC relevance: `agent_merge.py` is not an IIAC file, is not in `MATERIAL_GOVERNANCE_PATHS`, and no IIAC verifier, `held_paths.py` or workflow references it.

### 8.4 Carry-over (specification 1.8a rule 2)

| First-round item | At `ac333eac` | Basis |
|---|---|---|
| Product paths, 140 files (sections 3.1 to 3.8), P1 | carried over | `git diff 3369b19d ac333eac` over `intergrax`, `agents`, `applications` is empty |
| Five scripts, `pyproject.toml`, `.github`, `uv.lock` (section 4) | carried over | no change in the delta |
| F-G6-01 | carried over | code and security document unchanged |
| `agent_merge.py`, P2 | audited anew | changed |
| Matrix (a), (b), P3, P4 | repeated | evidence is SHA-bound |
| Activation verifier, P5 | repeated | evidence is SHA-bound |
| Plan traceability, ladder check, counters | repeated (all exit 0) | the delta changes the ladder, registers and manifests |

The carry-over statements are this auditor's own, about evidence this auditor produced. Rule 2 asks a party that did not produce the evidence to confirm it: that confirmation is left to the certifier.

### 8.5 Write set and matrix

`G5..ac333eac`: 147 files, +4379/-1093 (the first round's 146 plus `agent_merge.py`). (a) exit 0, 117 passed, 1 skipped in 609.75s (0:10:09), wall 613s. (b) exit 0, 82 passed in 261.14s (0:04:21), wall 264s. `verify_iiac_policy_activation`: exit 0, same output as in the first round.

### 8.6 Pin state observed

At `ac333eac` the G2 row of the SHA ladder and `held_path_freeze.v1.json` still name the void `3369b19d`, and `verify_held_path_freeze` exits 1 (`DENIED: scripts/governance/agent_merge.py`). This is the expected state before a new pin, not a finding on the candidate; the new pin is not part of the audited commit. The record changes under `docs/` (OD-AF-50, OD-AF-54, gates record, manifests) are pin-record matters and are not an input to this verdict.

### 8.7 Findings and limits

| Id | Severity | Condition | Finding |
|---|---|---|---|
| F-G6-01 | INFO | Retrieval poisoning defence | As in section 5. |
| F-G6-02 | INFO | Merge guard debt ruling rule | Novelty is decided on the citation text (normalised path, anchor, commit) without reading the record: another commit, or a shorter or URL-form path, counts as new and routes to elevated; the independent review (C4) is the substantive check. Inferred from `agent_merge.py:1294-1324`, not executed. Not introduced by this delta. |

0 BLOCKER, 0 CRITICAL, 0 MAJOR, 0 MINOR, 2 INFO. Verdict at `ac333eac83a428f0db1f986fe63234cfb826320f`: **PASS**.

Limits of section 7 apply at the new SHA. In addition: the session id of the repair session was not given to the auditor; candidate-stage CI at the new SHA was not inspected. A sub-agent hook refused one read-only search command of this round: `PreToolUse:Bash hook error: a sub-agent never merges (agent_id is set); ...`; the source was then read with the file read and search tools, and no merge or merge-tool command was run.
