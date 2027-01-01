# Questions that wait for the Operator

Built from `CROSS_CUTTING_REGISTER.json` at input revision `6580e658a9` (ECS-S5-42-REG9). One line needs one answer, recorded as an OPD number; nothing here is an acceptance. Answered questions left the list: their rows cite the OPD and name the work.

## A. Decide before the joint qualification or EC PRODUCT COMPLETE

| # | Question | Rows | Options and consequence of each | Recommendation | An accepted limitation reopens on |
| --- | --- | --- | --- | --- | --- |
| A1 | Must the durable task queue get an admission limit? | DSTQ-NO-ADMISSION-LIMIT, S34V4-10 | (a) accept the unbounded queue by OPD number: exit 4 stands on the locked envelope, no code changes, producers get no backpressure. (b) order an admission limit: new code and tests before the candidate is pinned. | (a) for the ENVELOPE_ONLY scope. | a deployment where a producer can stay above capacity |
| A2 | Are the stated limits of the audit repairs (Kafka legacy messages, partial scheduler report, kept idempotency claim, late bind_run failure) acceptable? | FIXW-LIMIT-LEGACY-MSG, FIXW-LIMIT-SCHEDULER, FIXX-LIMIT-CLAIM, FIXX-LIMIT-BIND-RUN | (a) accept all: no code changes; the drain step and the notes of the migration text apply. (b) name limits to repair: code and tests before the candidate is pinned. | (a). | a lost job, a missed foreign due row, a claim that blocks a safe retry or a bind_run failure in an installation |
| A3 | Must decision checkpoints left in the public schema be checked at open? | FIXW-LIMIT-PUBLIC | (a) accept with an upgrade note: old decision checkpoints can stay unread without a signal. (b) extend the check: a small code change and test. | (b) if the check stays cheap, otherwise (a). | decision state found missing after an upgrade |
| A4 | Is an in-memory governance audit trail acceptable on the shipped hosts? | FIXX-LIMIT-AUDIT-SINK, WL7G-AUDIT-RETENTION | (a) accept with the limit stated: events are lost at restart and beyond 10000, and reads are refused after a drop. (b) wire a durable sink: new code and an outage rule before the candidate is pinned. OPD-08 covers the E4 host duty only. | (a) for publication, (b) before a deployment that needs the trail. | a deployment that needs a complete audit trail |
| A5 | Accept the remaining DynamoDB behaviour (resent delete answers False, extra requests, stale index row)? | FIXM-F9, FIXM-F14, FIXM-F16 | (a) accept by OPD number: behaviour stays, proven on fake tables only; F16 still ends the former partition query once no old writer remains. (b) order another delete or conditional-write protocol: code and tests before the candidate. | (a). | a wrong delete answer that a caller acts on, or a measured cost that matters |
| A6 | Accept the PostgreSQL cases left by direct construction and caller statements? | PGS-DECISION-DIRECT, PGC-CALLER-STATEMENTS | (a) accept by OPD number: direct construction of the frozen persistence class writes to public; name the statement timeout in deployment guidance. (b) order a change of the frozen execution baseline and further bounds. | (a). | a product caller that constructs the class directly |
| A7 | Is in-process admission evidence enough for finding F10 (no RabbitMQ exhaustion case)? | DSX-F10 | (a) accept as a limitation: F10 is dispositioned; RabbitMQ exhaustion stays untested. (b) order a RabbitMQ exhaustion case: write it and add it to the DK5 session (needs a consent that covers it). | (a). | a resource exhaustion fault on RabbitMQ |
| A8 | Is the use of Celery in the WL-6 evidence approved? | S34V4-CELERY | (a) approve: the evidence stands. (b) exclude it and rerun WL-6 without Celery: one more run before the candidate. | (a); it is evidence only and adds no vendor to the product. | Celery being proposed as a product dependency |
| A9 | Are existing run manifests with an unrecorded environment acceptable? | DSX-E2-RES | (a) accept the historical manifests: E2 settles, new runs record the versions. (b) repeat the runs: needs infrastructure consent. | (a). | a result that cannot be reproduced on a recorded environment |
| A10 | Which post-freeze audit tasks serve the surfaces without a verdict? OPD-07 asked for ARCH-FREEZE tasks and rejects FRZ rows as surface verdicts; ARCH-FREEZE closed without them. | C-SKILL-X, C-PDC-X, C-CONFIG-X, C-GOV-X, C-CTRL-X, C-EBH-567, C-SURFACES-NO-VERDICT | (a) name audit tasks (a requirement change for the plan): the surfaces can get results on the candidate. (b) replace OPD-07 so that a cited closed row serves a surface, per surface. (c) leave them: each stays an exact blocker and the campaign cannot claim the surface. | (a), on the final candidate. | not a limitation |
| A11 | Decide the COMPAT-X classifier sources (missing helper, process-global state, persisted_without_version candidates). | S2-F7, RP5-5b-7-CLS, C-COMPAT-X | (a) authorise the classifier change: identity check and surface verdict can be completed. (b) record the limits: both stay incomplete. | (a). | the classifier changing or a new persisted type without version |

## B. Decide for publication or EC CLOSED

| # | Question | Rows | Options and consequence of each | Recommendation | An accepted limitation reopens on |
| --- | --- | --- | --- | --- | --- |
| B1 | After recertification and independent review, accept each exception record HPX-0001 to HPX-0013? | PUBDEC-3-EXCEPTIONS | (a) accept record by record: the listed paths can be published. (b) refuse: those paths stay refused. OPD-145 does not approve them. | (a), per record, after its review. | a change of a path the record covers |
| B2 | Is migration text B-M5 enough for the BackgroundWorkerConstructor break? | AUDB-F5 | (a) publish B-M5 with a stated reason for no deprecation entry. (b) add a deprecation entry or shim: code before publication. | (a). | an installation that injects its own constructor and fails |
| B3 | Decide PT-PB and the meaning of the empty replay blocker register. | C-REPLAY-X, A5-007-B6 | (a) record both decisions after the ledger rows and a replay run: ROADMAP-REPLAY-X can be judged. (b) order the register to be populated first. Without either the gate stays red or vacuous. | (a). | a new path without a ledger row |
| B4 | How is the EBH-7 requalification decided, including the N/A disposition of the five DTO fields? | KR-09, B:EQOA-A7-028, B:EQOA-A7-031, B:EQOA-A7-009 | (a) run the replay first and decide on its result: slower, evidence based. (b) record dispositions without replay: rows close on judgement only. OPD-126 and OPD-09 do not decide it. | (a). | a change of one of the five fields or their use |
| B5 | Record the disposition of A3-004 and A3-030 on the independent verdicts MET WITH LIMITS? | A3-004, A3-030 | (a) record both as met with the limits of ECS-S5-28/INDEPENDENT_VERDICT_M3.md (or leave it to the ARCH-FREEZE owner): the rows can be dispositioned. (b) order one clean targeted replay and a broad run at one revision: new runs, consent needed. Until then both stay blocked. | (a). | one of the cited tests or runs being shown not to cover its row |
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

### Owned by ARCH-FREEZE

| Rows | What is missing |
| --- | --- |
| KR-08 | IIAC rebind at the final product tree and the 13 not-run nodes (AFS-W4-02) |
| A0-007 | activation record bound to G2 (IIAC owner, AFS-W4-02) |
| A7-029 | admission text OD-ARCH-FREEZE-01 (12-26 section 6: ARCH-FREEZE, EC waits) |
| A6-004 | criterion-level mapping of part (b); the pin part is met |
| B:EQOA-A7-013 | register closure of EDER-F-0192 and EDER-D-0111 (OPD-124, impact assessment delivered) |

### Work the campaign does itself

| Rows | Work |
| --- | --- |
| R-REG5-LKW-TEST-COVERAGE, B:EQOA-A5-015, B:EQOA-A5-010 | ECS-S6-01: the consented CI run (OPD-131, OPD-132, OPD-146) and the DUP-X judgement |
| S34V4-2, DSX-F3, S34V4-PHYSICAL, DSX-F8 | ECS-S5-34-DK5: the consented Docker session (OPD-147); S34V4-2 needs a growth criterion first |
| A2-002, B:EQOA-A2-027 | ECS-S6-01: joint revision, SKILL-X inventory, independent review (OPD-02, OPD-116, OPD-136) |
| B:W2:ECS-S5-14 | ECS-S6-01: check that the OPD-135 limitation is in the published text |
| PUBDEC-1-PHASE, PUBDEC-2-REOPENS, PUBDEC-4-EBH7, PUBDEC-5-REFREEZE | publication (OPD-143, OPD-145, OPD-144, OPD-145) |
| FIXQ-COVERAGE-BINDING | repair the three broker compositions that run without a coverage |
| FIXO-V6 | design an enqueue contract that serves both the retry of the file watcher and a settled run id |
| FIXD-H5, FIXE-CONTAINER-ENTRY | decide from the architecture and repair: dashboard tenant rule; container process root |
| B:EQOA-A4-039 | owners reword the duplicate labels; the Operator is needed only if names change |
