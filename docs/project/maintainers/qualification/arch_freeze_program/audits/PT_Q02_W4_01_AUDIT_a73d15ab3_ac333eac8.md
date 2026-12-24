# AFS-W4-01 PT-Q02 independent pre-freeze audit, range a73d15ab3..ac333eac8

## 1. Subject and SHAs

| Name | SHA |
| --- | --- |
| Range base | `a73d15ab341b30e9748aad03894f6faa75ad4e09` |
| Previous PT-Q02 PASS subject (carry-over) | `bcb445293091656b47c22d6589b23398c0c23666` |
| Head examined by the five section audits (S) | `2e641faa1053aaf5a9188a6c85e341e14a562ec0` |
| Earlier G2 of this audit, pin void (S2) | `3369b19d159fece383f96c6abb856ae0f4045bf8` |
| G2 (tree `0d24673a8c6912150763e363e8e57d82e831c000`) | `ac333eac83a428f0db1f986fe63234cfb826320f` |
| Pin head P (PR 2299, branch `afs-w7-05-g2-package`) | `b0fca63afd5fa27a03055b80867838d84ae6b8a9` |
| Merge commit M of PR 2299 and `development` head | `1a692da773424d3700d69147d25af202a8f65042` |
| `development` before the merge | `cd52492304400b576d63878cbca37fd6bf70091e` |

The first draft of this part audited S2 and rated D-01 violated. That pin is void. D-01 was changed in `212fe74d52`, `afa2dc63fd` and `ac333eac83`; I rated the intermediate candidate `afa2dc63fd` violated (a citation held in `closure_evidence` still counted as new). This text replaces that draft.

## 2. Scope

All product and IIAC changes in `a73d15ab3..G2` (AFS-W4-01: goal, scope, E-14 confirmation; contract C-AUD; acceptance "verdict exactly PASS; any finding returns to W3 and a new G2"). Repetition after S2 is limited to the affected work (specification section 1.8a rule 2): the difference `3369b19d1..ac333eac8`.

## 3. Method

- Code read at G2 (diffs and files). No test was run. Two repository verifiers were run at P and again at M. CI runs were read with `gh run view`.
- `a73d15ab3..bcb445293` is taken by carry-over (section 5). `bcb445293..G2` is covered by five section reports used as working material, not evidence, plus my own re-examination (section 6). Items judged at S2 are re-judged or carried as section 7 states.
- Ratings come from the code. Where an item rests on a record or a section report only, the text says so.

## 4. Step 2: G2 identity and determinism, at the merged `development` head M

| Check | Command or source | Result |
| --- | --- | --- |
| Merge | `gh pr view 2299`, `git rev-parse` | merged 2026-12-24T06:44:57Z as M, parents `cd5249230...` and P; `origin/development` = M; tree of M `3c7c08686d523d56d95928e15984b0de74db5f34` |
| M against P | `git diff --stat P M` | empty: the tree of M is the tree of the pin head |
| G2 ancestor of `development` | `git merge-base --is-ancestor G2 M` | exit 0 |
| Freeze record at M | `held_path_freeze.v1.json` | `g2_sha` equals G2; the re-pin appended one history entry naming OD-AF-50 (section 4.2) |
| G2 ladder row and manifest pins at M | ladder, `manifests/FINAL_INDEX.json` | as read at P (same tree): G2, "pinned by the delegate under OD-AF-51", not ratified; merged by a merge commit, as the row requires |
| Held-path identity G2..M | `git diff --name-only G2 M -- <held paths>` | 0 paths |
| Last commit changing a held path | `git log -1 M -- <held paths>` | G2 |
| Held change S..G2 | `git diff --name-only S G2 -- <held paths>` | `scripts/governance/agent_merge.py` only (audited, section 7.1) |
| Held-path freeze at M | `uv run python scripts/governance/verify_held_path_freeze.py --repo-root . --head HEAD` | exit 0, "FREEZE_HOLD: 0 held path(s) changed since ac333eac..., 0 without a valid exception" |
| Manifest drift at M | `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | exit 0, "OK: the final manifests of G2 ac333eac... match the HEAD tree" |
| Candidate-stage CI at G2 | `gh run view 51457388850` (`ci full`, dispatch) | success, head G2; 16 jobs success, 14 skipped |
| Candidate-stage CI at G2 | `gh run view 51456259322` (`pull_request` Regression gate) | success, head G2; `governance-fast` job 159010241771 success |
| Candidate-stage CI at G2 | `gh run view 51456259188` (boundary-gates) | success, head G2 |
| Development-stage run at M | `gh run view 51529389294` (`push` Regression gate) | **in progress** when this report was written (`governance-fast` job in progress); not judged here |

Differences from the brief: the manifest drift script is under `scripts/maintenance/`, not `scripts/governance/`; the freeze verifier requires `--repo-root` and `--head`. The same two verifiers also exited 0 at P before the merge.

### 4.1 E-14 determinism

The specification ties G2 to "the `development` commit after the last product change (including Enterprise Campaign product work)", "deterministic, confirmed by PT-Q02 (E-14)". Section 1.8 (OD-AF-53) lets the candidate be the head of a package branch and splits the AFS-G2-01 checkpoint into a candidate and a development stage. OD-AF-53 was carried by PR 2299 and takes effect when the Operator merges it; GitHub shows the merge made by the repository owner account, which I take as the Operator's merge (not verified further), so it is in force (the register row still carries its pre-merge word PROPOSED).

G2 is deterministic in the sense of E-14: it is a commit of `development`, it is the last commit that changes a held path as of M, the held paths at M are identical to those at G2, and the pin record, freeze record, ladder row and manifests name this one SHA with one tree. Any later held change would end this.

The AFS-G2-01 checkpoint verification is a different question. Its development stage (run 51529389294) was still in progress; I do not judge it and I claim no checkpoint PASS. Under section 1.8 a red development stage is a BLOCKER due before FCS.

### 4.2 Pin condition "one appended history entry" (section 1.8a)

Against `development` before the merge (`g2_sha` `a07699795568a1778e1e7a49528eaccc4d3ee721`) the record at P has three appended entries, all naming OD-AF-50: the void pins of `21a03723e` (`e8f969f4fd`) and `3369b19d1` (`d6aac8f244`), and the re-pin to G2.

Decision: the condition is met. It describes the pin change, and the re-pin appends exactly one entry. The two others remain from void, unmerged pins; `_check_tampering` in `scripts/governance/verify_held_path_freeze.py` refuses removal or change of a committed history entry, they do not change the effective `g2_sha`, and OD-AF-50 discloses them ("History entries of the freeze record"). The other reading (the pull request as a whole appends three) is recorded as observation P-1.

## 5. Carry-over of `a73d15ab3..bcb445293` (section 1.8a rule 2)

| Link | Result |
| --- | --- |
| `a73d15ab3` ancestor of `bcb445293`; `bcb445293` ancestor of G2 | yes |
| W4-01 report files and audit register after `bcb445293` | commits `b22aec1d8b` (PR 2125: reports committed) and `49bd1b23eb` (AFS-W4-03, register rows); no file of them differs between S2 and G2 |
| Audit `35fbfa7ff` (FAIL: F1, N1, F5), delta re-audit `35fbfa7ff..bcb445293` (F1, N1 closed; PASS pending F5, N3) | both reports committed |
| F5 and N3 closed at `b22aec1d8b` | verified at S2 and unchanged: freeze record `g2_sha` = `bcb445293`, reports and register committed, `bcb445293..b22aec1d8b` docs only (17 files) |

Result: carried over. Limits on that evidence: the first audit sampled 12 of 146 IIAC delta paths and executed nothing; the closure confirmation is a row of `ARCH_FREEZE_AUDIT_REGISTER.md` with no separate report file.

## 6. Coverage of `bcb445293..G2`

Held files changed at G2: 194 with rename detection (5145 insertions, 1559 deletions), 195 with `--no-renames`. The set is the one of S2: the only held file changed since S2, `agent_merge.py`, was already in it. The five section scope lists (A 40, B1 20, B2 67, C 55, D 13) therefore still equal the `--no-renames` list, without overlap.

Own re-examination (made at S2; every file named here is byte-identical at G2 except `agent_merge.py`, re-examined at G2):

- A (14): `retrieval_security.py`, `retrieval_security_wiring.py`, `codecraft/autonomous_work_adapter.py`, `codecraft/ownership.py`, `human/pause.py`, `nexus/tools/invoker.py`, `sandbox/manager.py`, `sandbox/session.py`, `sandbox/session_tenant.py`, `task/task.py`, `task/task_metadata_bridge.py`, `task/task_run_bridge.py`, `tools/sqlite_idempotency_store.py`, `workspace/manager.py`.
- B1 (15): `fastapi_core/app_factory.py`, `fastapi_core/errors/untrusted_task_state.py`, `runs/{default_service,router,service,store_base,store_memory,store_runtime}.py`, `platform/enterprise_audit/impact_map.py`, `queueing` broker worker base, document store task queue, Kafka worker, `task_index.py`, `worker/execution.py`, `worker/registry.py`.
- B2 (whole section diff): among others `contracts/agent_run.py`, `debug/{app,router}.py`, `redis_idempotency_store.py`, `integrations/registry/catalog.py`, `tools/execution_models.py`, the platform tool bundle and service, the sandbox tool modules, `registry/wiring.py`.
- C (21): attestation demo router; governed contractor orchestrator, follow-on admission and router; lab `factory.py`, `run_tenant_gate.py`, `settings.py`, `wiring.py`, router; legal `wiring.py`, `manifest.py`, `runtime_bridge.py`, tenant binding test; LKW composition, `indexing_governance.py`, router; `declarative_tool_wiring.py`, `environment_wiring.py`, `harness_task_routes.py`, `lab_fastapi.py`.
- D (all 13 files).

No mandatory violation was found. In particular: a caller cannot set the runtime-owned human approval state (`task_metadata_bridge.py:421` removes it), runs without a recorded owner answer 404, and the lab tenant gate wraps the execution port handed to every lab route.

### 6.1 Difference `3369b19d1..ac333eac8` (15 files) and its effect on every item

Changed: `scripts/governance/agent_merge.py` (held), `tests/unit/governance/test_publication_contract.py`, and 13 files under `docs/`: the G2-01 candidate gates record, the operator decision register, the SHA ladder, the deferred findings list (only the DF-140 row), the freeze record, five manifest files, OD-AF-50, OD-AF-54 (new at G2; I had read it at the earlier pin head).

| Item | Touched by a changed file | Judgement at G2 |
| --- | --- | --- |
| D-01 | yes (guard and its test) | re-judged: not violated (section 7.1) |
| D-05 | yes (guard) | re-judged: the change narrows only `_debt_ruled` and adds two helpers; the two classes moved under OD-AF-33 are as before; rating holds |
| P-1 | yes (freeze record) | re-judged (section 4.2): three entries instead of two; rating holds |
| A-01 | yes (rests on OD-AF-50) | re-judged: OD-AF-50 at P still attributes the `f89abcaa30` hunk to the ruling 4 repair `fcf6743849`; rating holds |
| B1-I-04 | yes (rests on OD-AF-50) | re-judged: OD-AF-50 at P maps held paths to commits (parts 0-3); rating holds, rests on the record |
| C-04 | yes (rests on OD-AF-50) | re-judged: the ruling 7 list with commits per path is present; rating holds |
| C-05 | yes (OD-AF-50, OD-AF-54) | re-judged: `a22387f89a` and `1f03bf8adc` are covered as before and OD-AF-54 (ratified) covers the listed changes without a blocker; rating holds. The record states that many ruling 7 rows rest on uncommitted session records and that the red node of `9a172b9a79` is recorded as undecided; that sentence was already in the record at S2 |
| A-05, B1-I-01, B1-I-02, B1-I-03 | file only (deferred findings list) | the rows they refer to (DF-109, DF-126, DF-086, DF-084) are unchanged; only DF-140 changed; earlier judgement holds |
| A-02, A-03, A-04, B2-01 to B2-05, C-01, C-02, C-03, D-02, D-03, D-04 | no | the code, tests and records each one cites are not among the 15 files; earlier judgement holds |

## 7. Per-item verdicts

Classes: RESIDUAL and FOLLOW-UP are proposals; "closed" means the code or record at G2 or P answers the item.

### 7.1 D-01 (MINOR in section D): not violated. Proposed class for the remaining limits: RESIDUAL

Condition: C-GATE ("executable, deterministic, fail-closed; has a negative test proving it blocks the violation it guards"), and the reservation of accepting, deferring or lowering a debt to the Operator, which this guard enforces.

Evidence at G2, `scripts/governance/agent_merge.py`:

- lines 996-999, the stated rule: "the row newly cites the ruling record at an exact commit ... in acceptance_record or operator_ruling_ref, one the prior row held in no field";
- line 1318: `held = {_debt_citation(found) for text in _debt_strings(prior) for found in DEBT_RULING_REF_RE.finditer(text)}`;
- line 1322: `if found and _debt_citation(found) not in held:`.

`_debt_strings` walks every value and key of the prior row, nested lists and dicts, without recursion. Negative cases are in `tests/unit/governance/test_publication_contract.py` (from line 401), with a positive case for a new citation beside an older one (line 426). From code reading only; I ran no test. OD-AF-50 and the gates record report 302 passed for that file at G2 (run by the orchestrator, not verified by me).

| Path tried, one change | Result from the code |
| --- | --- |
| citation held in `closure_evidence`, written into either ruling key, plain or respelled | stays Operator |
| the same, held inside prose, a list, a nested dict or a dict key | stays Operator |
| citation moved from `closure_evidence` into a ruling key | stays Operator |
| space or note around it, letter case, `./`, `//`, `/./`, `x/../`, leading `../` or `/`, copy or move between the two ruling keys | stays Operator |
| 41 or more hex characters, abbreviated or upper-case commit on the new side | not a citation |
| a different citation beside an older one in another field | elevated, as intended |

Remaining limits. None lets one change pass on a citation the prior row holds in a readable spelling.

1. Two merged changes. `closure_evidence` and the other `DEBT_RECORD_KEYS` (line 960) may be rewritten by an agent, so change 1 removes or garbles the citation there (elevated) and change 2 writes it into a ruling key, where it counts as new (elevated). The guard compares base and head only. This reaches 175 rows of the current register, all superseded or withdrawn. It grants nothing beyond limit 2, which needs one change.
2. Kept on purpose (orchestrator): the same record at another commit, another anchor or another path counts as new, whether or not it exists or holds a ruling; a new row may cite a ruling another row uses. Content is left to the independent review.
3. A prior value in a spelling the pattern reads as a different path or not at all is not held: a URL or other text glued before the path, backslashes, a `_` directly after the commit, a short or upper-case commit, a path without its leading directories. The register has no such value (scan at S2, file unchanged: 0 citation-like strings the pattern misses, 0 matches not starting with `docs/`).

If "an old citation covers no later change" were meant over a row's history and not only between base and head, limit 1 would make this item violated. I read it as a rule of one change, which is what the module comment states. Optional hardening (not made here, held path): removing a citation the prior row holds, from any field, is Operator tier.

Changed lines, new items: none violated, none not decidable.

### 7.2 Other MINOR items: not violated

| Item | Condition | Violated | Evidence at G2 | Proposed class |
| --- | --- | --- | --- | --- |
| A-01 `f89abcaa30` without task id | change authority (pin: held change repairs a BLOCKER) | no | `intake_runner.py:152` return annotation only; OD-AF-50 attributes the hunk to the ruling 4 repair `fcf6743849` | closed |
| B2-01 `SkipValidation` on contract dict fields | none | no | `contracts/agent_run.py:96` `details: Annotated[JsonObject, SkipValidation] \| None = None`, also lines 169, 171. From reading, a non-mapping value is no longer rejected; not executed | FOLLOW-UP |
| C-01 `build_legal_skill_profile` without a test naming it | C-PROD (test of changed behaviour) | no | `tests/unit/applications/test_legal_host_skill_selection.py:49-76` asserts the selected and left-out skills through `build_legal_environment_profile` | closed |
| C-02 provisioning module without a test naming it | C-PROD | no | `indexing_governance.py:60-75` delegates to it; `local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py` asserts content, retry and conflict refusal (e.g. lines 258-259, 294-295) | closed |
| D-02 review record says "PENDING REVIEW" | OD-AF-28 R4 independent review | no | `w7_records/AFS_W7_08_R4_ALLOWLIST_REVIEW_RECORD.md:6`; `w7_records/AFS_W7_08_BND_ROW_RECORD_M3PPPP.md:24-30` records an independent row audit covering the three reviewer checks and names the stale line | FOLLOW-UP |

### 7.3 INFO items

None violates a mandatory condition.

| Item | Note from the code or the section report | Proposed class |
| --- | --- | --- |
| A-02 removed path still in the impact map | `impact_map.py:280` comment states it is kept on purpose | FOLLOW-UP |
| A-03 shadow workspace uses the raw tenant id as a directory | `shadow_workspace.py:69` `root = base_dir / tenant_id / task_id / ws_id`; line not changed in the range; no escape demonstrated. If the Operator treats it as a security defect it must not go to the register | FOLLOW-UP |
| A-04 `noqa: UP035` as a line pin | `nexus/orchestration/long_running_bridge.py:8`; import-style lint only, no runtime or boundary effect | RESIDUAL |
| A-05 single effect of a repeated answer shown in-process only | section report; no failure shown, DF-109 related | RESIDUAL |
| B1-I-01 exact impact-map rules narrow the FULL default | DF-126 covers the modules with FULL impact | FOLLOW-UP |
| B1-I-02 `Infinity` in the task index | DF-086 | FOLLOW-UP (on record) |
| B1-I-03 DF-084 row stale | section report | FOLLOW-UP |
| B1-I-04 authority of six commits by subject only | OD-AF-50 maps the held paths | RESIDUAL |
| B2-02 test-only unrestricted registration | `integrations/registry/catalog.py:42-60`: refused unless `_pytest` is loaded; production policy applies by default | RESIDUAL |
| B2-03 tenant read refusal of the delivery ledger in debug routes | `debug/router.py:261,660,672`: refuses; fail-closed | RESIDUAL |
| B2-04 secret tools confine paths by the host tenant, not the run tenant | `tools/providers/platform/service.py:48-62`: fails closed without a tenant; before the range the path was not confined, so the change only narrows. No application under `applications/` names these tools. Limit: skill presets that enable the platform bundle were not traced to every host | FOLLOW-UP |
| B2-05 deleted module still in the impact map | same as A-02 | FOLLOW-UP |
| C-03 `except Exception` maps to 502 | `intergrax/applications/harness/lab_fastapi.py:79-83`; the caller metadata refusal at line 75 is outside the `try`; an error raised during execution is still refused, with a less precise status | FOLLOW-UP |
| C-04 path-level authority for some commits | OD-AF-50 maps each path to commits (ruling 7 list) | closed |
| C-05 "repairs a BLOCKER" not shown for section C changes | OD-AF-50 covers `a22387f89a` (restores line endings, no net change) and `1f03bf8adc` (ruling 7); OD-AF-54 records the Operator's acceptance of the changes that repair none. Several ruling 7 rows rest on uncommitted session records | closed |
| D-03 commit attribution inferred | section report | RESIDUAL |
| D-04 counters accept an N/A row outside X-3 | `scripts/governance/arch_freeze_counters.py:111` checks OPEN rows; DF-122 is related (X-1 row marked PASS) | FOLLOW-UP |
| D-05 two merge-guard classes moved from Operator to elevated | authorized in OD-AF-33 (PR 2227); the defect in one of them was D-01 | RESIDUAL |

### 7.4 Own observation

| Item | Note | Proposed class |
| --- | --- | --- |
| P-1 three history entries relative to `development` | section 4.2 | RESIDUAL |

### 7.5 Section verdicts for this audit (items only; not the AFS-W4-01 verdict)

| Section | Mandatory condition violated |
| --- | --- |
| A | none |
| B1 | none |
| B2 | none |
| C | none |
| D | none |

Counts: violated 0; not decidable 0; observations with a proposed class 20 (18 section items, P-1 and the remaining limits of D-01); closed by code or record 5 (A-01, C-01, C-02, C-04, C-05). Total 25 (24 section items and P-1).

## 8. Verdict

**PASS**

Subject: `a73d15ab3..ac333eac8` (G2), with G2 determinism (E-14) confirmed at M. No mandatory condition was found violated and no item is undecidable.

Acceptance of AFS-W4-01 reads "verdict exactly PASS; any finding returns to W3 and a new G2", and section 1.8a rule 4 states that its classification does not relax that sentence. Rule 4 also says what a finding names: the mandatory condition, the violation and the evidence. My 20 observations (18 section items, P-1 and the remaining limits of D-01) stand against this as follows.

- None of the 20 has a mandatory condition that is violated at G2. They are therefore observations, not findings, and none returns to W3. The PASS does not rest on reclassifying a finding. The brief cites the precedent of a PASS at `bcb445293` with INFO items on file.
- If the deciding authority reads "any finding" to include every recorded observation, this result would not meet the acceptance. I do not adopt that reading.
- Every class (RESIDUAL or FOLLOW-UP) is a proposal. Acceptance of a RESIDUAL is reserved to the Operator, and a RESIDUAL is not FIXED. The rows belong in `ARCH_FREEZE_DEFERRED_FINDINGS.md`; I did not write them.
- A security defect or a required test is never placed in that register. I rate none of the 20 as either. A-03 (raw tenant id as a directory) and B2-04 (secret tool paths confined by the host tenant) are the two nearest to security: no escape was demonstrated, and the range does not widen either. If the Operator judges one to be a security defect, it becomes a finding and this verdict no longer stands.
- D-01 is rated as a rule of one change (section 7.1). Read over the history of a row, it would be violated.

This verdict is for AFS-W4-01 only. It is not a checkpoint PASS, a ratification of the pin or a qualification status.

## 9. Independence

Auditor session `a6a2e5eaa43e89142`. I produced no change in the range. I am not the G2 pin delegate (`af4cbc38c95855f1f`) or activation delegate, not the IIAC Session B auditor (`aed9407bdd783b333`) or certifier (`a52480d181289aa81`), and not the auditor of AFS-W7-03, AFS-W7-04 or AFS-W8-03. My id differs from the implementer sessions listed in `IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_G6.md`: `ae4731b86e48c982b`, `a786083f71774952f`, `a5037e071d9618790`, `ace4253f909cc4085`, `a723114c2fe61a1da`, `af0da29c082b09b52`, `a0295563d3fbe4cde`, `ab1f65b7856e0158f`, `a26d09046dc20a520`, `aac1feb88e6ba6658`, `aae7a6b7c104481da`, `a2a58ee29355e01a9`, `a60a786b38e7b41ee`, `a6576cd0408920fbb`, `a5c0f25993c660e19`, `a6e2e3899ea272f37`, `a4e6a9b158127162d`.

Disclosure: my interim reports on D-01 named the open paths and a minimal repair, and the repair of another session follows that shape. I wrote no line of it and changed no tracked file.

Limit: the five section reports and the commits carry no session ids of their authors.

## 10. Limits

- No test executed; D-01 and B2-01 rest on code reading.
- Not every one of the 195 held files was read by me; the rest rests on the section reports as working material.
- Verifiers were run in the auditor worktree (at P and at M).
- CI: the three candidate-stage runs at G2 were read by run and job conclusion only, not by log. The development-stage run 51529389294 at M was in progress; its result is not part of this report. Which job runs `test_publication_contract.py` was not traced.
- Local runs reported by OD-AF-50 and the gates record (B4 preflight, replay-X and others) were not re-run or verified.
- Pin conditions other than those of section 4 are the delegate's to show and are not judged here. For information: the DF-140 row says it is closed only as far as its evidence goes, and the gates record names what that evidence does not cover.

## 11. Proposed row for `ARCH_FREEZE_AUDIT_REGISTER.md`

| Audit | Subject SHA / range | Verdict | Report / evidence |
| --- | --- | --- | --- |
| AFS-W4-01 PT-Q02 audit | `a73d15ab3..ac333eac8` (G2) | PASS | `audits/PT_Q02_W4_01_AUDIT_a73d15ab3_ac333eac8.md` |
