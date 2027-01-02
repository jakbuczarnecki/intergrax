# Questions that wait for the Operator

Built from `CROSS_CUTTING_REGISTER.json` at input revision `e62b9dc87a` (ECS-S5-42-REG11). One line needs one answer, recorded as an OPD number; nothing here is an acceptance. Decided questions are listed under "Decided"; repaired questions left the list and their rows cite the commit. Ids are not renumbered: A3, A12, A13, A15, A16, A17 and A23 are repaired, A25 to A29 are new. The sentences of A14, A19, A24 and of list B were carried over and not re-verified in the code at this refresh, except where they name HPX numbers or ARCH-FREEZE.

## A. Decide before the joint qualification or EC PRODUCT COMPLETE

| # | Question | Rows | Options and consequence of each | Recommendation | An accepted limitation reopens on |
| --- | --- | --- | --- | --- | --- |
| A14 | Accept that some Kafka run id records are never removed? In practice: records of tasks trimmed from the 5000 row index, or of an enqueue that crashed half way, stay in the key value store for ever. | FIXAA-AA5 | (a) accept by OPD number: slow growth of keys. (b) order an expiry or a cleanup, with code and a test. | (a). | key growth that matters, or a run id that must be reused |
| A19 | Is the DUP-X semantic matrix the directory tests/qualification/dup_x, and are the ENT-AUDIT semantic checks (ENT_AUDIT_X_SEMANTIC=1, no CI job) part of the one ENT-AUDIT run? In practice: the run list is open until this is fixed (JOINT_RUN_PLAN Q2). | JOINT-Q2 | (a) yes to both: one defined run. (b) no: name the other scope, or the items stay open. | (a). | not a limitation |
| A24 | Accept the two notes of the tenant check: the gate copies fields by hand, and LKW jobs parked before the service identity change resume as a user? In practice: a new task field can be lost at the gate; an old parked job keeps the old principal type (the second point was not re-run here). | TEN3-F6-F8 | (a) accept by OPD number, and resume or drop parked jobs before the upgrade. (b) order the copy by replacement and a migration of parked jobs. | (a). | a new task field, or a parked job from before the change |
| A25 | Accept that two overlapping first Kafka enqueues of one run id can leave the task index PENDING while the status says SUCCEEDED? In practice: listings are wrong and `purge_completed` never removes the task. | FIXAC-AC1 | (a) accept by OPD number for this candidate. (b) order the index write to follow the status, with a test of the index status: a repair after publication, or before it at the price of a new candidate. | (a) for this candidate, repair afterwards. | a task that stays PENDING in the index in an installation |
| A26 | Accept that a settled watcher failure keeps the debounce clock, so a later large file can be published while still being copied? In practice: a partial file can be ingested once; further writes normally trigger another ingest. | FIXAC-AC2 | (a) accept by OPD number and write it in the upgrade text. (b) order a clock reset after a settled failure, with a test: after publication unless a new candidate is accepted. | (a) for this candidate, repair afterwards. | a partially ingested file that stays so |
| A27 | Accept that a task which was published and failed quickly is reported as `background_ingest_task_settled_failed`? In practice: the operator is told it was never published, although it ran. | FIXAC-AC3 | (a) accept by OPD number; the upgrade text (C-M16) says it. (b) order a separate reason for a task published in this cycle, with a test, after publication. | (a). | an operator action that depends on the task not having run |
| A28 | Accept that a non-strict Governed Contractor host with an identity provider compares no tenant on the dashboard? In practice: a caller verified for any tenant reads the operator tenant's totals. | FIXAC-AC6 | (a) accept by OPD number: this mode is not for a shared identity provider. (b) order the host to bind its `app_id` tenant, with a test, after publication. | (a), stated in the deployment text. | a multi-tenant identity provider in front of a non-strict host that a network can reach |
| A29 | Accept that a freshly generated product host and a strict `HarnessApplication` cannot be composed at all? In practice: the scaffold output does not start (no durable profile revision store; with the product profile no document store). It is so at the base too. | FIXAC-COMPOSITION | (a) accept by OPD number and publish it as a known limit of the scaffold and of `HarnessApplication`. (b) order the repair as a separate task after publication. | (b), and state the limit in the published text. | an installer who needs a generated product host or a strict `HarnessApplication` |

## Decided

Recorded in `../OPERATOR_DECISIONS_2026-12-26.md` section 11 (2027-01-02). The reopening conditions are in the rows of the register. The decisions give no verdict, no run result and no exception record.

| # | OPD | Decision | What stays to be done |
| --- | --- | --- | --- |
| A1 | OPD-150 | No admission limit on the durable task queue: accepted limitation. | Align two evidence documents (S34V4-10). |
| A2 | OPD-152 | Stated limits of the audit repairs: accepted limitations. | Nothing. |
| A4 | OPD-151 | In-memory governance audit trail accepted for publication. | A durable trail before a deployment that needs it. |
| A5 | OPD-152 | Remaining DynamoDB behaviour accepted. | End the former partition query once no old writer remains (FIXM-F16). |
| A6 | OPD-152 | PostgreSQL cases and timeouts accepted. | Name the statement timeout in deployment guidance. |
| A7 | OPD-153 | In-process admission evidence is sufficient. | Nothing. |
| A8 | OPD-153 | Celery in the WL-6 evidence: sufficient, evidence only. | Nothing. |
| A9 | OPD-153 | Old run manifests without an environment description accepted. | Nothing. |
| A10 | OPD-154 | One joint independent review on the final candidate. | The review; it gives no status by itself. |
| A11 | OPD-155 | The COMPAT-X classifier change is authorised, no check weakened. | Work item ECS-S2-01-CLX. |
| A18 | OPD-148 | ENT-AUDIT once as a separate CI job; `prod_q`, Local Workspace tests and DUP-X once locally. | The runs, on the final candidate. |
| A20 | OPD-149 | The three `pdc_x` nodes, the ext4 node and the two EBH-7 nodes do not count. | Show each as red in the joint record. |
| A21 | OPD-156 | Placeholder images of four hosts accepted. | Repair before the first deployment; not deployable until then. |
| A22 | OPD-157 | Body identity without login accepted for local use only. | Do not expose the host to a network in that mode. |

## B. Decide for publication or EC CLOSED

| # | Question | Rows | Options and consequence of each | Recommendation | An accepted limitation reopens on |
| --- | --- | --- | --- | --- | --- |
| B1 | After recertification and independent review, accept each exception record HPX-0002 to HPX-0014 (HPX-0001 is taken by Adaptive Harness)? | PUBDEC-3-EXCEPTIONS | (a) accept record by record: the listed paths can be published. (b) refuse: those paths stay refused. OPD-145 does not approve them. | (a), per record, after its review. | a change of a path the record covers |
| B2 | Is migration text B-M5 enough for the BackgroundWorkerConstructor break? | AUDB-F5 | (a) publish B-M5 with a stated reason for no deprecation entry. (b) add a deprecation entry or shim: code before publication. | (a). | an installation that injects its own constructor and fails |
| B3 | Decide PT-PB and the meaning of the empty replay blocker register. | C-REPLAY-X, A5-007-B6 | (a) record both decisions after the ledger rows and a replay run: ROADMAP-REPLAY-X can be judged. (b) order the register to be populated first. Without either the gate stays red or vacuous. | (a). | a new path without a ledger row |
| B4 | How is the EBH-7 requalification decided, including the N/A disposition of the five DTO fields? | KR-09, B:EQOA-A7-028, B:EQOA-A7-031, B:EQOA-A7-009 | (a) run the replay first and decide on its result: slower, evidence based. (b) record dispositions without replay: rows close on judgement only. OPD-126 and OPD-09 do not decide it. | (a). | a change of one of the five fields or their use |
| B5 | Record the disposition of A3-004 and A3-030 on the independent verdicts MET WITH LIMITS? | A3-004, A3-030 | (a) record both as met with the limits of ECS-S5-28/INDEPENDENT_VERDICT_M3.md (only the Operator can: the former ARCH-FREEZE owner closed on 2027-01-01): the rows can be dispositioned. (b) order one clean targeted replay and a broad run at one revision: new runs, consent needed. Until then both stay blocked. | (a). | one of the cited tests or runs being shown not to cover its row |
| B6 | Re-affirm or refuse the DP-07 decision behind A2-036? | W4-A2-036 | (a) re-affirm: the blocker closes. (b) refuse: the finding stays open. No delegate signs it. | (a), after reading the evidence. | a change of the signed subject |
| B7 | Confirm or re-sign the seven HIST answers of A7-017? | W4-A7-017 | (a) confirm: the row closes. (b) change an answer: the affected record is redone. | (a). | a change of a HIST answer's subject |
| B8 | Publish the signed TRACE-X lineage rows (SIGN-6) for A7-020? | W4-A7-020 | (a) publish: the roadmap owner then supersedes the two rows. (b) refuse: the finding stays blocked. | (a). | not a limitation |
| B9 | Is the lost original capture of A2-051 accepted as a limitation? | B:EQOA-A2-051 | (a) accept under OPD-03 with an owner (QUAL-X) and a reopening condition: the row is dispositioned. (b) keep it blocked until the capture or command is supplied. | (a). | the capture being found or a result that depends on it |
| B10 | Who owns the A1-012 limitation and what reopens it (OPD-03)? | B:EQOA-A1-012 | (a) name both: the row is dispositioned. (b) withdraw the limitation: a fix is needed. | (a). | as named in the answer |
| B11 | What is the SSOT-D3 decision of A7-030? | B:EQOA-A7-030 | (a) decide it as PROD-Q / TOOL-LIFE-X owner: that part closes. (b) defer: the part stays a blocker. | (a). | not a limitation |
| B12 | Accept that the 92-file run list of verdict 5 cannot be reproduced? | V5-R5-1, KRT-D6-REPAIR | (a) accept as not reproducible: the rows are dispositioned once the other child rows settle. (b) supply the list: the failures can be bisected. | (a). | the combined-run failure recurring |
| B13 | For Redis ledger records written under the old key (tenant containing ':' or '%'), migrate or accept? | TLXV3-F2 | (a) accept as a limitation stated in the migration text: old records become invisible. (b) order a migration or dual read: code and a Redis run. | (a) if no such tenant id is in use, otherwise (b). | a tenant id with ':' or '%' in an installation |

## C. Not a question for the Operator

### Blocked by the environment freeze: record as not run

| Rows | What is not run |
| --- | --- |
| V3-LIVE-STORES, TLX-C-F5, TLXV3-NV-1, R-X4-E2E-KAFKA-NOT-RUN, KR-12 | live stores and brokers outside the consented sessions |
| V5-R5-6-EXTRAS, SKX-QDRANT, PDC-D3-F02-EXTRAS, KR-06, R-REG5-OLLAMA-TESTS | optional packages, Qdrant and Ollama not available |
| DSX-WL7-SOAK | the 4 h test is excluded by OPD-140 and OPD-147; 14400 s stays NOT PROVEN, nothing accepted |
| FIXZ-LIMIT-LIVE | no live PostgreSQL permission setup or real broker for the FIXZ repairs |
| B:W2:ECS-S5-13 | PostgreSQL contract tests not covered by OPD-147 (E4 = OPD-08, E5 = OPD-101 delivered) |

### Formerly owned by ARCH-FREEZE (closed on 2027-01-01)

Nobody is named for these since the closure. The Operator can name a post-freeze owner; until then they stay exact blockers. The same holds for the other register rows whose owner starts with "Who can act now".

| Rows | What is missing | Who can act now |
| --- | --- | --- |
| KR-08 | IIAC rebind at the final product tree and the 13 not-run nodes (former AFS-W4-02) | nobody named |
| A0-007 | activation record bound to G2 (former IIAC owner, AFS-W4-02) | nobody named |
| A7-029 | admission text OD-ARCH-FREEZE-01 (12-26 section 6 left it to ARCH-FREEZE) | nobody named; the Operator decides |
| A6-004 | criterion-level mapping of part (b); the pin part is met | nobody named; the campaign arranges the independent check |
| B:EQOA-A7-013 | register closure of EDER-F-0192 and EDER-D-0111 (OPD-124, impact assessment delivered) | nobody named |

### Work the campaign does itself

| Rows | Work |
| --- | --- |
| R-REG5-LKW-TEST-COVERAGE, B:EQOA-A5-015, B:EQOA-A5-010 | ECS-S6-01: the consented CI run (OPD-131, OPD-132, OPD-146) and the DUP-X judgement |
| S34V4-2, DSX-F3, S34V4-PHYSICAL, DSX-F8 | ECS-S5-34-DK5: the consented Docker session (OPD-147); S34V4-2 needs a growth criterion first |
| A2-002, B:EQOA-A2-027 | ECS-S6-01: joint revision, SKILL-X inventory, independent review (OPD-02, OPD-116, OPD-136) |
| B:W2:ECS-S5-14 | ECS-S6-01: check that the OPD-135 limitation is in the published text |
| PUBDEC-2-REOPENS, PUBDEC-4-EBH7, PUBDEC-5-REFREEZE | publication (OPD-145, OPD-144, OPD-145); the phase switch is no publication step (OD-AHE-01) |
| S2-F7, RP5-5b-7-CLS, C-COMPAT-X (classifier part) | ECS-S2-01-CLX: the classifier change (OPD-155) |
| C-SKILL-X, C-PDC-X, C-CONFIG-X, C-GOV-X, C-CTRL-X, C-EBH-567, C-SURFACES-NO-VERDICT | one joint independent review on the final candidate (OPD-154) |
| S34V4-10, FIXM-F16 | the remaining steps of A1 and A5 |
| FIXAA-AA3, FIXAA-AA4, FIXAA-AA6, FIXAA-AA7, FIXAA-AA8, FIXAA-LIMIT-CONSTRUCTOR, FIXAB-AB2, FIXAB-AB3, FIXAB-AB5, FIXAB-LIMIT-BSON-TYPES, INVOKER-INV3, FIXY-Y3, FIXZ-Z2, FIXZ-Z3, FIXAC-AC4, FIXAC-AC5, FIXAC-AC7, FIXAC-AC8, FIXAC-AC9, FIXAC-AC10 | later repairs after this candidate; the Operator is needed only to order one earlier |
| B:EQOA-A4-039 | owners reword the duplicate labels; the Operator is needed only if names change |
