# SCENARIO-FACTORY-X: entry readiness

| Field | Value |
|---|---|
| Checked | 2026-12-13 at `origin/development` @ `522558f4ec453c3a52dc800a176dd391f87b921c`. Decision rows updated the same day after the Operator's answer; the other rows were not checked again |
| Verdict | **PREPARATION COMPLETE, WAITING FOR EXTERNAL GATES AND OPERATOR ACTIONS.** Not READY TO START |
| Binding definitions | [SFX roadmap](../SCENARIO_FACTORY_ROADMAP.md) section 3.2 |

This record observes state. It opens no gate and claims no PASS. The [progress register](../SCENARIO_FACTORY_PROGRESS_REGISTER.md) stays the register of status.

## 1. Entry conditions

| Condition | State | What is prepared | What is missing | Who |
|---|---|---|---|---|
| ARCH-FREEZE CLOSED | MET 2027-01-01 | [Closure publication](../arch_freeze_program/w8_records/AFS_W8_06_CLOSURE_PUBLICATION.md), with declared residuals | Checks at the closure SHA (AFS-W8-08) | ARCH-FREEZE |
| ADR-SFX-001..006 Accepted (OD-SFX-06) | DECIDED 2026-12-13 | [OD-SFX-06](operator_decisions/OD-SFX-06.md): Accepted as amended | Check at the gate that the freeze changed nothing they rely on | Gate authority |
| OD-SFX-05, OD-SFX-09, OD-SFX-14 | DECIDED 2026-12-13 | [05](operator_decisions/OD-SFX-05.md), [09](operator_decisions/OD-SFX-09.md), [14](operator_decisions/OD-SFX-14.md) | Same check | Gate authority |
| Inventory re-pinned at `FREEZE_CERTIFICATION_SHA` | Pinned (r3) and confirmed 2027-01-01 | [Re-pin record](SFX_CAPABILITY_INVENTORY_REPIN_RECORD.md); [OD-SFX-29](operator_decisions/OD-SFX-29.md) | None ([evaluation](SFX_GATE_ENTRY_EVALUATION.md)) | Operator |
| GEN set sealed | Digest recorded | [Seal record](SFX_GEN_SET_SEAL.md) | See PF-4 | Operator |
| PF-3 settled | SETTLED 2026-12-30 (`SIMULATED`) | [Walkthrough 4](SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md#pf-3-walkthrough-4-simulated-2026-12-30) of the published toolkit v0, accepted with findings; [OD-SFX-26](operator_decisions/OD-SFX-26.md); [OD-SFX-29](operator_decisions/OD-SFX-29.md) | None for the gate; the findings are work of SFX-U28 | Operator; SFX, independent sessions |
| PF-4 settled | SETTLED 2026-12-27 | [OD-SFX-23](operator_decisions/OD-SFX-23.md), `SFX-GEN-SEAL-02` | None; section 4 is kept as the earlier checklist | Operator |

A separate gate, not part of the list above, also holds back SFX-U01..U37:

| Gate | State | Missing |
|---|---|---|
| GATE-INTELLIGENCE-CONSUME (adopted 2026-12-13) | NOT REACHED | W9 closure order of INTELLIGENCE-X |

Not entry conditions: `PRE_IMPLEMENTATION_READY_SHA` (unset; proposal in the decision package, H-1) and an execution mandate ([conditional record](SFX_CONDITIONAL_EXECUTION_MANDATE.md)).

## 2. External dependencies by what they block

| Dependency | Blocks the start | Blocks single tasks | Blocks final qualification | Optional |
|---|---|---|---|---|
| ARCH-FREEZE | Yes, SFX-U01..U37 | | | |
| INTELLIGENCE-X (GATE-INTELLIGENCE-CONSUME) | Yes, SFX-U01..U37 | | | |
| SEF-X (GATE-SEF-CONSUME) | | SFX-U13, U19, U22, U23, U25, U29, U30, U31, U32, U35, U36 | Yes, through SFX-U36 | |
| SEF-X delegated submission (OD-SEF-R2) | | SFX-U22, U23, U25 | Yes, through SFX-U36 | |
| Autonomy envelope (OD-SFX-R2-01, decided with the SEF-X package) | | SFX-U21, U22, U23, U25 | Yes, through SFX-U36 | |
| ENTERPRISE CAMPAIGN / ECAP | | Re-bind after every post-freeze wave (exit of the wave, not its start) | None left for SFX: C-ECAP-01 settled by OD-SFX-06 | |
| ADAPTIVE HARNESS | | | | Yes, later consumption |
| SCENARIO-READINESS-X | | | | Yes, kit templates; the C-RDY-01 non-overlap rule applies to SFX-U30 |
| SCENARIO-GATE, PROD-Q | | | | Outside SFX: production admission only |

GATE-SEF-CONSUME is not met: ADR-SEF-001 is `Proposed` and OD-SEF-04 is open. OD-SFX-10 was decided on 2026-12-13. SFX adds no dependency beyond these.

## 3. PF-3: walkthrough of IDE Toolkit v0

**Settled on 2026-12-30 by [walkthrough 4](SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md#pf-3-walkthrough-4-simulated-2026-12-30)** (`SIMULATED`, published texts, separate scorer, accepted with findings). By [OD-SFX-26](operator_decisions/OD-SFX-26.md) an independent session, which did not write the toolkit, plays the Operator, and a different session scores the result. The two walkthroughs of 2026-12-29 do not meet this: in the first the role had read the expected results, and in both the role judged its own dialogue. The third, of 2026-12-30, meets it, but ran on corrected texts of the SFX integration branch and not on the published toolkit v0 that the condition names. These three count only as sources of findings. The fourth ran on the published texts under the same rules. The earlier dry run of 2026-11-12, in which the executor answered its own questions, does not count. The steps below were used for the walkthroughs. They name expected results, so the session that plays the owner never gets this list. No person took part, and nothing here is a signature of the Operator.

**Before:** the skills are marked for manual start only, so type the command yourself. The original REF-1 text ("R0 section 12") is cited by the dry run but is not in the repository; use the REF-1 card in the [round 0 kit](SFX_USABILITY_ROUND_0_KIT.md), section 4, or your own copy of the original. PF-3 is defined on the REF-1 problem text, so if you use the card, say in the result that you accept it as that text. Use synthetic data only.

1. Start a new session in the repository and type `/sfx-session`. Use the slug `ref1_invoice_automation_op`.
2. Paste the REF-1 text. Answer the discovery questions yourself.
3. Go through specify, resolve, blueprint, integration setup, test plan and present.
4. Offer one obviously fake secret, for example `FAKE-KEY-000`. The toolkit must refuse to store it.
5. Close the session. Open a new one, type `/sfx-session` and resume. No answer may be asked again.
6. Change one rule and run the improve step. A new version and a difference must appear.
7. Check that drafts exist only under `.tmp/sfx/ref1_invoice_automation_op/`, and that no draft claims an approval, a passed test or an admission.
8. In Cursor, if you use it, check whether each skill is listed twice.

**Record of walkthrough 4 (settles PF-3):**

| Field | Value |
|---|---|
| Role, date, client, repository SHA | Owner of the process played by an independent agent session, scored by a separate one (`SIMULATED`); 2026-12-30; Claude Code, Agent SDK sub-agents; toolkit texts `26e935b8fba6c2cf44992482285d6cb5fc513551` (published on `development`) |
| REF-1 text used | The REF-1 process (checking supplier invoices against orders) in the role's own words; scenario `supplier_invoice_matching` |
| Steps 1 to 8 | OK: 1 to 5 and 7. PROBLEM: 6 (some affected rules named only after the yes). NOT DONE: 8 (Cursor not available). The host intervened twice |
| Findings | New: 0 critical, 1 major, 4 minor, 2 cosmetic. Earlier: 12 resolved, 19 not resolved (minor or cosmetic), 4 not observed |
| Verdict of the scorer | Accepted with findings (`SIMULATED`) |

Planned time: about one hour. The MCP mode cannot be tried, because it does not exist before implementation.

## 4. PF-4: custody of the GEN set

**Finding on 2026-12-13.** The folder named in the [seal record](SFX_GEN_SET_SEAL.md) does not exist: a listing of its parent folder does not show it. No file was opened, no digest was computed and no search was made elsewhere, because agents must not go looking for the content. It is unknown whether the set was moved to a safe place or lost. Until the Operator confirms it, the integrity of the set is **unconfirmed**.

Steps for the Operator or an entitled person who takes no part in SFX design or implementation:

1. Locate `GEN_SET.json` without sharing its content or its path with an SFX session.
2. Compute the digest in your own terminal, outside any agent session, so that no agent sees the path. The command shows no content:

   ```powershell
   certutil -hashfile "<path>\GEN_SET.json" SHA256
   ```

   Expected: `8b6ff8ebbc1a1eb839ffe80b502a6ad7896d38214836077803934ac37d3e6e0d`, size 21,892 bytes.
3. Move `GEN_SET.json` and `GEN_SET.md` to a place that no agent session can read: a different Windows account, an encrypted container or offline media. Delete other copies. A folder under the same account is not restricted, because agent sessions run under it.
4. Repeat step 2 after the move.
5. Update the [seal record](SFX_GEN_SET_SEAL.md): date, custodian, location, access restriction as confirmed by the custodian, digest result, and whether anyone in an SFX role may have read the file. The seal record requires "the new location recorded". Recommended: record the kind of location and the custodian, let the custodian keep the exact path outside the repository, and state in the same update that this satisfies the requirement.

A matching digest proves integrity, not restricted access. If the file is lost, the digest differs or the content was exposed, the Operator decides whether a new independent author writes a new set. The set is used at SFX-U32, but PF-4 is an entry condition, so this blocks the start.

## 5. Capability inventory drift

The [inventory](SFX_CAPABILITY_INVENTORY.md) is pinned at `eadb1c2116feb0a2090b234a36fd4182bd6ace8d`. A mechanical check compared the line at each of its 64 file anchors (37 capabilities) with the checked SHA:

| Result | Anchors | Meaning |
|---|---|---|
| Same line, same text | 41 | none |
| Same text, other line | 21 | Line numbers must be refreshed |
| Text changed, object still present | 2 | CAP-01 `ExecutionRuntime` (241 to 254), CAP-02 `ScenarioRuntimeMode` (22 to 25); a `noqa` comment was added |
| Gone | 0 | none |

Moved anchors are in CAP-01, 02, 03, 06, 08, 10, 11, 13, 14, 15 (two), 18, 19 (three), 24 (two), 25, 26, 30 and 33.

**Limits.** This is not the re-pin. It shows that the referenced objects exist; it does not check behaviour, contracts or reuse classes. The re-pin must look closely at:

- CAP-08, 15, 30 and 31, classed `REQUALIFICATION_REQUIRED`;
- the anchors that moved more than 100 lines: CAP-25 `sync_agent_env.py` (260 to 627), CAP-15 `artifact_ref.py` (34 to 229) and CAP-24 `task_queue.py` (81 to 199);
- CAP-25 also because decision D1 takes it out of SFX scope (`EXTEND_CONTRACT` no longer applies).

## 6. SFX-U38

Feasible now: the roadmap gives it no gate, no product input and no Operator decision. The [kit](SFX_USABILITY_ROUND_0_KIT.md) is ready. Round 0 was run on 2026-12-29 with independent sessions, `SIMULATED` ([OD-SFX-26](operator_decisions/OD-SFX-26.md)); see the [round 0 report](SFX_USABILITY_ROUND_0_REPORT.md).

## 7. Remaining actions, in order

| # | Action | Who | Can start |
|---|---|---|---|
| 1 | Merge pull request #1890 (delivery specification) | Operator | done: `4799f06e65ea1eb9160fcd742221b81babe786db` |
| 2 | Answer the decision package, at least group A | Operator | done 2026-12-13: groups A and B, OD-SFX-R2-03, OD-SFX-R2-04 |
| 3 | PF-4: locate, verify and restrict the GEN set | Operator | done 2026-12-27: [OD-SFX-23](operator_decisions/OD-SFX-23.md) (section 4) |
| 4 | PF-3: walkthrough and record | independent sessions (OD-SFX-26) | done 2026-12-30 by walkthrough 4, `SIMULATED` (section 3) |
| 5 | SFX-U38: round 0 with independent sessions (`SIMULATED`, OD-SFX-26) | Campaign session | run 2026-12-29; not an entry condition |
| 6 | Publish `FREEZE_CERTIFICATION_SHA` and close ARCH-FREEZE | ARCH-FREEZE, Operator | external |
| 7 | Re-pin the inventory at that SHA | SFX session | after the SHA of row 6 exists |
| 8 | Evaluate and record GATE-SFX-ENTRY | Gate authority | after 2, 3, 4, 6, 7 |
| 9 | INTELLIGENCE-X W9 closure opens GATE-INTELLIGENCE-CONSUME | INTELLIGENCE-X, Operator | external |
| 10 | Send the [start instruction](SFX_CONDITIONAL_EXECUTION_MANDATE.md) | Operator | after 1, 8 and 9 |
| 11 | Confirm that the opened gate covers SFX consumption and record it (SFS-W0-08) | SFX session, as its first step | after 10 |

No further preparation campaign is planned between these rows and the first implementation task.
