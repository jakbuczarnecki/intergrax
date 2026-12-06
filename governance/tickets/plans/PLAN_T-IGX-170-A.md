# EXEC-ENV decision wave 1 - closing the Intergrax Execution Environment

Status: DECISION PACKAGE (architect, 2026-12-06). Nothing approved, nothing implemented. Baseline: `development` @ `56df0c42f`.
Goal (Operator, 2026-12-05): sessions on parallel roadmaps merge into `development` themselves; one shared environment,
no per-roadmap edits. Mode: decide once in this wave, then run without per-step pings; light checks only.

## 1. Status

Works: guarded agent merge `igx_gov merge` (C1-C8, `scripts/governance/agent_merge.py:7-34`) with strict exact-ID record
grammar (`agent_merge.py:180-203`), no roadmap literal in C7 (`agent_merge.py:21-24`), `--dry-run` (`agent_merge.py:954`);
settlement T-IGX-154-A closed (`governance/tickets/T-IGX-154-A.md:46`), F01/F02/F03/F05 PASS. What still blocks "done":
(a) on 2026-12-06 every ticket took four hand-merged PRs (#949, #953, #954, #956, #958). The cause is the process,
not path protection (see the correction below). (b) #866 `ticket-governance` red: an unmet settlement criterion
(`EXEC_CONTRACT_FINAL_SETTLEMENT_PLAN.md:164`). (c) F04/F06/F07/F08 not dispositioned. (d) #955 and T-IGX-152-A open.

**Premise correction (verified).** `governance/tickets/T-IGX-*.md` and `plans/PLAN_T-IGX-*.md` are agent-mergeable
(`governance/merge_policy/protected_paths.yaml:20-21`), not protected. Ticket-only PRs fall back to a human merge for
these reasons instead:

| Cause | Evidence |
|---|---|
| Delegation and decision records can never be agent-merged | `protected_paths.yaml:28-31` (`docs/*delegation*`, `*decision_register*`, `*authorization_record*`) |
| Approval-only PR has no review, so C4 fails | `agent_merge.py:690-692` |
| New plan: write set is read from the plan on `origin/development`, so exit 3 | `agent_merge.py:638-647` |
| Changed approval block (re-approval) is exit 3 | `agent_merge.py:625-626` |
| A ticket without `Implementer session:` / `## Review` cannot be agent-closed | `agent_merge.py:676-678`, `:690`; T-IGX-152-A has neither (grep) |
| Ticket-only commits after the reviewed sha ARE allowed (closure can ride in the implementation PR) | `agent_merge.py:16-17`, `:711-716` |

Consequence: if the wave PR carries the ticket scaffold and plan, and each ticket ships approval + implementation +
review + closure in one PR, a routine ticket needs zero human merges. No change to `agent_merge.py` or
`protected_paths.yaml` is required (pilot to confirm with `--dry-run`).

## 2. Decisions

| ID | Question | Options | Recommendation | Consequence | Operator actions |
|---|---|---|---|---|---|
| D-1 | How do tickets get delegate authority and agent merge with the fewest human merges? | A: one Operator-signed wave record per wave (`docs/project/maintainers/qualification/`, exact IDs under `## Authorized tickets`), merged by the Operator together with the wave's ticket scaffolds and plans; then one PR per ticket (delegate approval -> implementation -> `Review: PASS` -> `closed`) merged by `igx_gov merge`. B: A plus a policy change so approval-only PRs skip C4 (edits protected `agent_merge.py`; needs a ticket, independent audit and Operator merge). C: status quo (4 human merges per ticket) | **A** | Human merges per wave: 1 (instead of 4 per ticket). Ticket files stay under C8 (another ticket's protected fields lead to exit 3, `agent_merge.py:576-594`). Wave scope is fixed: an extra ticket needs an addendum, and ranges are refused (`agent_merge.py:34`) | 1 signature + 1 merge per wave |
| D-2 | #866 red: 6 historical commits lack `Ref:` (`verify_commit_ticket_refs.py`, `ticket-governance.yml:59`). The gate has no exemption mechanism; only the skip env exists, and CI ignores it (`verify_commit_ticket_refs.py:167-178`) | A: new exact-6-SHA evidence list read from a trusted ref (pattern of F01 `verify_ticket_approvals.py:9-11`), evidence only, no authority; needs a ticket and an independent audit, Operator merge (`scripts/` not agent-mergeable). B: close #866 unmerged and record the residual; `main` promotion stays blocked while those commits sit in the range. C: Operator merges #866 by GitHub override (human setting) plus a register row | **A** if the Operator judges an exact-SHA list (all other commits stay strict) not to be CI weakening; otherwise **B** | A: #866 green with no rewrite. B: dev->main promotion stays open (the agent-merge goal targets `development`, so it is unaffected). C conflicts with the no-weakening rule, not recommended | A: 1 merge + 1 audit start; B: 1 close + 1 register row |
| D-3 | F04: items absent from the signed AF record, incl. T-IGX-115-A. Its `Delegation:` points at its own ticket file (`T-IGX-115-A.md:40`), outside the record dir (`agent_merge.py:129`), so C1 fails | A: Operator addendum A7 (separate file, exact IDs under `## Authorized tickets`, `SETTLEMENT_PLAN.md:190-192`) with T-IGX-115-A + routine F04 items; 115-A re-approval in the wave PR (block change = exit 3). B: drop 115-A, re-plan | **A** | Material items (BND-CLOSURE, REQUAL-HIST-PASS, ECAP-16, ROADMAP, KR class) stay decided individually and are excluded from A7 | 1 signature (rides in the D-1 wave PR) |
| D-4 | F07: no validator reads the AF record status line (`SETTLEMENT_PLAN.md:24`) | A: formally accept: authority = Operator-only merge (`protected_paths.yaml:31`) + C1 sha ancestry; register row A6 (`SETTLEMENT_PLAN.md:187-189`). B: build a status-line validator | **A** | No code. The signed text stays immutable. B would hard-code one record format into a neutral tool | 1 register row (in wave PR) |
| D-5 | F06: `stage`/`rung` are type-checked only (`agent_merge.py:306-317`) | A: accept as provenance labels; control = exact JUnit node-ID set + `expires`; `expected_red: []` (`protected_paths.yaml:101`). B: enforce stage (small ticket; needs a stage source the neutral tool lacks, `SETTLEMENT_PLAN.md:23`) | **A** | Wording already corrected by 154-A. B adds a roadmap stage source to a neutral tool, against the shared-environment goal | 1 register row (in wave PR) |
| D-6 | PR #955 (draft): `evol-x-b4-preflight`, `ent-audit-fast` as `informational_checks` | A: Operator marks ready and merges. B: close | **A**. Verified by the orchestrator: `origin/development` @ `4c497f5c5` already reads `informational_checks` in `load_policy` (T-IGX-157-A, `agent_merge.py:276-298`); #955 only adds two names + tests | Non-required red checks stop blocking agent merges | 1 ready + 1 merge |
| D-7 | T-IGX-152-A delivered and settled by 154-A but `plan_approved` (`T-IGX-152-A.md:31`) | A: close it in the wave PR (personal approval `:17`; it has no Implementer session or Review, so it cannot be agent-closed). B: separate Operator-merged closure PR | **A** | Ticket state matches what was delivered | 0 extra |
| D-8 | ARCH-FREEZE contract rev. 3 E-1..E-15 (`ARCH_FREEZE_EXECUTION_CONTRACT_PLAN.md:3`, `:160-172`) not approved; PR-1 waits for an independent shared-environment audit; **that audit's status is unknown** (no record found; source is Operator memory `project_af_exec_contract_rev3_parked`) | A: keep parked; commission the env audit after this wave's DoD holds, so it audits the final environment. B: commission the audit now | **A** | No re-audit of a moving target; ARCH-FREEZE product work stays waiting | 1 audit start later |
| D-9 | Commit right for the approval and review lines: `may_commit` exists only for the Implementer session (`role_registry.yaml:41-54`); no delegate role exists (grep) | A: one-sentence `role_registry.yaml` edit: the Delegate session and Reviewer session named in a ticket may commit only their own block/lines in that ticket file, on the ticket branch (protected path, rides in the wave PR). B: implementer transcribes them (weaker independence) | **A**; VERIFY how #949 committed its approval first | Closes the gap under D-1. Independence stays at C4/C5 | 0 extra (wave PR) |
| D-10 | F08: USD cost not measurable | A: register row "out of scope for EXEC-ENV" (`SETTLEMENT_PLAN.md:200`). B: telemetry ticket | **A** | None | 1 row (wave PR) |

## 3. Definition of done (Execution Environment)

| # | Criterion | Measured by |
|---|---|---|
| DoD-1 | A routine non-protected ticket goes approval -> merge with 0 human merges after the wave record | pilot PR merged by `igx_gov merge` exit 0; `gh pr view` merger = agent route; merging session differs from implementer and reviewer |
| DoD-2 | Human merges for N routine tickets in a wave = 1 | count of Operator merges in the wave = 1 |
| DoD-3 | Second roadmap uses the same tools unchanged | `git diff` of `agent_merge.py`, `protected_paths.yaml`, `ticket_approval.py` between wave PR and pilot = empty |
| DoD-4 | #866 resolved per D-2 | A: rerun green, run id in ticket; B: closed + register row |
| DoD-5 | F04, F06, F07, F08 dispositioned | A7 merged; register rows for F06/F07/F08 |
| DoD-6 | #955 merged, T-IGX-152-A `closed` | `gh pr view 955`; `T-IGX-152-A.md` lifecycle |
| DoD-7 | No signature written by an agent; no history rewrite; no CI weakening | review of wave PR diff: every `Approved: operator @` line in an Operator commit; every `Authorized:` line is either Operator-written or a marked transcription of an Operator chat decision in a record the Operator merges |

## 4. Execution after approval (ordered)

| Step | Work | Who | Merge | Light check |
|---|---|---|---|---|
| X0 | #955 ready + merge (D-6) | Operator | Operator | required checks green |
| X1 | Draft wave PR: wave record template (D-1), A7 addendum template (D-3), register-row templates D-4/D-5/D-10/D-2, `role_registry.yaml` sentence (D-9), 115-A re-approval scaffold (D-3), 152-A closure (D-7), pilot ticket + plan | implementer subagent (ticket T-IGX-<w>-A, Operator-approved) | - | `verify_ticket_lifecycle` on new tickets; `sync_agent_env.py --check` if applicable |
| X2 | Review wave PR diff (no signature filled by agent, exact IDs only) | reviewer subagent | - | read-only |
| X3 | Write signature/`Authorized:` lines, commit, ready, merge | Operator | Operator (1) | required checks green |
| X4 | Pilot ticket T-IGX-<p>-A (routine docs, e.g. `docs/project/technical/guides/EXEC_ENV_WAVE_FLOW.md`): delegate approval commit -> implementation -> `Review: PASS @ <sha>` -> `closed` | delegate session / implementer subagent / reviewer subagent | `igx_gov merge --dry-run`, then real, by a third session | dry-run exit 0 |
| X5 | 115-A continues on the agent route under A7 | per its ticket | agent | dry-run exit 0 |
| X6 | D-2 A only: ref-evidence ticket; independent audit; rerun #866 | implementer + independent auditor | Operator (1) | targeted pytest of the gate only |
| X7 | Record DoD-1..7 evidence in the wave ticket; print summary | orchestrator | agent (ticket-only) | - |
| X8 | D-8: commission shared-environment audit | Operator | - | - |

Escalation triggers: pilot dry-run fails on a condition other than the ones listed in section 1 -> ESCALATION
(plan/code contradiction); any need to edit `agent_merge.py` or `protected_paths.yaml` -> D-1 option B (ticket +
independent audit); D-9 VERIFY shows a different established route -> adopt it, drop the D-9 edit.

## 5. Operator block (copy, fill, commit personally)

```
EXEC-ENV decision wave 1 (agent-env/plans/EXEC_ENV_DECISION_WAVE_1.md @ <sha40>)
<Operator approval line: kind operator, ISO8601 timestamp with offset, written by the Operator>
D-1: <A|B|C>   wave record path: docs/project/maintainers/qualification/<EXEC_ENV_WAVE_1_RECORD>.md
D-2: <A|B|C>   (A only if I judge the exact-SHA list not to be CI weakening)
D-3: <A|B>     A7 IDs: T-IGX-115-A, <exact IDs>
D-4: <A|B>
D-5: <A|B>
D-6: <A|B>
D-7: <A|B>
D-8: <A|B>
D-9: <A|B>
D-10: <A|B>
Standing: agents run X1-X7 without per-step pings; stop only on the escalation triggers above.
```

Wave record skeleton (the Operator writes the signed lines; agents leave the placeholders):

```
## Authorized tickets
| Ticket | Plan digest | Scope |
|---|---|---|
| T-IGX-<NNN>-<L> | <sha256> | <one line> |
<Operator authorization line, written by the Operator>
```

## 6. Execution (T-IGX-170-A)

Copy note: sections 1-5 above are the decision package `agent-env/plans/EXEC_ENV_DECISION_WAVE_1.md` copied
verbatim, except the two signature placeholders in section 5, which are rendered as descriptions in angle brackets
so that no agent-written file holds an approval-line literal.

Decision (transcription, not Operator-written): on 2026-12-06 the Operator typed in the chat of orchestrator session
`local_e5198970-57e0-4c2f-899c-ffac5ece2ba5`: "Zatwierdzam rekomendacje" (I approve the recommendations). This
selects the recommended option A for each of D-1..D-10. For D-2 it records the Operator's judgement that the
exact-SHA evidence list is not CI weakening.

Delivery: the wave PR (this plan, the tickets T-IGX-170-A, T-IGX-171-A and T-IGX-172-A with their plans, and the
wave record `DELEGATION_RECORD_EXEC_ENV_WAVE_1.md`) is Operator-merged. After the delegate session has written the
approval block of T-IGX-170-A, the implementer applies the write set below in one PR, which is Operator-merged
(protected paths `governance/agent-control-plane/` and `docs/*decision_register*`).

Step 0 (D-9 VERIFY): check how PR #949 committed its approval block (author session, commit, branch). If an
established route differs from the D-9 sentence, adopt it and drop the role registry edit (section 4 escalation
trigger).

## Write set

- `governance/agent-control-plane/role_registry.yaml` (D-9): one sentence: the Delegate session and the Reviewer
  session named in an approved ticket may commit only their own approval block or review lines in that ticket
  file, on that ticket's branch; this grants no other `may_commit`.
- `docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`: rows transcribed from the
  2026-12-06 Operator chat decision, each marked as a transcription and not Operator-written:
  D-4/F07 with the A6 text of the settlement plan (lines 187-189: the AF execution authorization record is signed,
  signature commit 46b164220 over signed text 25dcfbe52; the 'UNSIGNED' status line is pre-signature text kept
  unchanged because the signed text is immutable); D-5/F06 accepted as provenance labels; D-10/F08 out of scope
  for EXEC-ENV; D-8 rev. 3 parked until the shared-environment audit, commissioned after the wave DoD holds.
- `governance/tickets/T-IGX-152-A.md` (D-7): lifecycle `closed`, plus a checkpoint line: delivered and settled by
  T-IGX-154-A.
- `governance/tickets/T-IGX-170-A.md`: checkpoint with the DoD-1..DoD-7 evidence (section 3).
- `tests/unit/governance/test_claude_surface_unchanged.py`: re-pin the `governance/agent-control-plane` tree hash
  changed by the D-9 sentence, with a `# T-IGX-170-A (intentional)` comment, as T-IGX-123-A/145-A/152-A/154-A did.
- `governance/TRUSTED_POLICY_PIN.yaml`: re-pin the sha256 of `governance/agent-control-plane/role_registry.yaml`
  changed by the D-9 sentence, as T-IGX-154-A did (c7910418b).

## Tests (light only)

- `uv run python scripts/governance/verify_ticket_approvals.py --ticket governance/tickets/T-IGX-170-A.md`
- `uv run python scripts/governance/validate_policy_registry.py`
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`
- `uv run pytest -q tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_dcp_policy_registry.py`
- `uv run python scripts/governance/verify_trusted_policy_pin.py`

## Out of scope

Product paths (`intergrax/`, `agents/`, `applications/`), `.github/`, `scripts/`, GitHub rulesets and settings,
the signed AF record, Operator signature or authorization lines.
