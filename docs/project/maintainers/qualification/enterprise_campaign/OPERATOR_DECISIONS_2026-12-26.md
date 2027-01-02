# Operator decisions accepted on 2026-12-26 (OPD-101 to OPD-147)

This record states what the Operator accepted on 2026-12-26, so that campaign items can cite it by id. It continues `OPERATOR_DECISIONS_2026-12-14.md`. It sets no qualification status and closes no finding by itself: each item still has to meet its own criteria.

## 1. The question, the answer and how it is read

The orchestrator presented one list of 33 decisions with options and a recommendation per row, and asked (Polish, verbatim):

> "Czy przyjmujesz rekomendacje z listy (poza 28–30, które wymagają osobnych odpowiedzi)?"

The Operator's answer in chat, 2026-12-26, verbatim:

> "Przyjmuję rekomendacje"

English translation: "Do you accept the recommendations of the list (except 28-30, which need separate answers)?" / "I accept the recommendations."

Reading: rows 1 to 27 and 31 to 33 are decided as recommended. Rows 28, 29 and 30 had no recommendation and are **not decided**. The id is 100 plus the row number of the list.

## 2. Product behaviour

| Id | Subject | Decision | Bounds |
|---|---|---|---|
| OPD-101 | D6-11 / E5: a request with a tenant can access a resource without a tenant | Deny, unless the resource is explicitly declared global | First an inventory of the flows without a tenant, then the change with tests. Flows without a tenant are refused until they are declared. |
| OPD-102 | V4-R8: an LKW event rejected during shutdown is logged and lost | Accepted limitation: delivery at most once | Redelivery would be a new requirement. |
| OPD-103 | RP5-5b-5: owner accounting in `search_controller` is on by default | Confirmed | A test must pin the default. |

## 3. Accepted limitations

Owner of each: the Operator. The limitation stays recorded as a limitation, never as a fix.

| Id | Limitation | Reopen when |
|---|---|---|
| OPD-104 | V4-R2: a wrapping engine can declare production mode and delegate to a laboratory engine | such an engine appears outside tests |
| OPD-105 | TLX-R2, TLXV3-R2: a hung tool thread delays process exit (49 s in the trial) | a host needs a guaranteed shutdown time |
| OPD-106 | SKX-D8, SKX-D9 (EX-D1-06): `SkillHostLifecycleService` is composed in no host | the first host starts to use it |
| OPD-107 | SKX-O1: catalogue and installed skills cannot be pinned in one bundle (the system refuses) | a customer needs a mixed bundle |
| OPD-108 | SKX-PROMPT: the 153 delivered skill texts are generic | a skill is to be sold as specialised |
| OPD-109 | DSX-N4-RES: gate N4 is static analysis, not data-flow tracking | the gate lets a real defect through |
| OPD-110 | DSX-F12: the seed in the chaos matrix is only a label | random scenarios are required |
| OPD-111 | DSX-F6: the DIST-SCALE-X evidence package stays local and unpublished | an external auditor asks for it |
| OPD-112 | A1-011: no full matrix on live Redis for the idempotency ledger (OPD-03) | before the first production deployment with Redis |
| OPD-113 | A2-044: unrecorded file lists of W4 and W5 (OPD-03) | the originals are found, or the examined scope changes |
| OPD-114 | A2-046: unrecorded test ids of W7 run 4 (OPD-03) | as OPD-113 |
| OPD-115 | A2-030, parts b and d (OPD-03) | as OPD-113 |

## 4. Interpretation and statuses

| Id | Subject | Decision |
|---|---|---|
| OPD-116 | CUR-B1, CUR-B2: does a review by a separate AI session count as independent? | Yes, for the internal acceptance of the final EC candidate only, with the explicit note "AI session, not an external audit". It is no precedent for another revision. |
| OPD-117 | CUR-B4: DIST-SCALE-X has no Protocol 03 audit and the existing review is negative | Acceptance limited to the examined scope, and only after a positive independent review of the new runs |
| OPD-118 | C-VERIF-READING (A3-004, A6-004): is an exact blocker a disposition? | No. The item stays open until the blocker is removed. |
| OPD-119 | A2-015 | The audit is accepted as a later audit. It is not presented as an earlier one. |
| OPD-120 | A2-029: the author of the earlier EBH-6 audit is unknown | Downgrade the three records to "accepted by the Operator, not independent" |
| OPD-121 | A1-017: the roadmap states TOOL-LIFE-X as independently accepted | Settled under OPD-116 |
| OPD-122 | A2-017: stale PDC state record | Refresh it and rerun the PDC gate; impact unchanged |
| OPD-123 | A3-001: eight freeze-checklist statuses carry qualifiers outside the vocabulary | Move the qualifiers to a separate column; statuses unchanged |
| OPD-124 | A7-013: closure of EDER-F-0192 and EDER-D-0111 | Order it on the elevated path, with an impact assessment for FRZ-SEC-04 and FRZ-TEN-11 |
| OPD-125 | ECS-S2-01: the specification names 24 added and 2 removed members, the record holds 28 and 2 | Amend the Acceptance to 28 and 2, naming the four further members. The orchestrator prepares the pull request; the Operator merges it. |

## 5. Confirmations

| Id | Subject | Decision |
|---|---|---|
| OPD-126 | A2-033, A7-027, A7-028 (EBH-5, EBH-6, EBH-7) | OD-EBH5-03 (tests on live providers): deferred, owner Operator, reopen before the first production deployment. OD-EBH5-05 (historical DIST-SCALE evidence): accepted for the named SHA only. OD-EBH6-ADR-* and F02-14: tracked debt, owner Operator, reopen when the module concerned changes. |
| OPD-127 | ECS-S1-16: 14 merges to `development` with a red check | Confirmed as deliberate merges and recorded as exceptions, **not** as clean. Required `ci-smoke` red: #2058, #2059, #2060, #2285, #2286, #2287. Only `held-path-freeze` red: #2225, #2227, #2228, #2231, #2233, #2293, #2301, #2330. The final CI run checks the state of the dependencies. |

**Campaign-session note (2026-12-26; added by the session, not part of any decision; no decision row is changed).**

- OPD-127, further red checks: #2231 also had `governance-fast` red and #2330 also `arch-freeze-manifest-drift` red. Both checks are informational in the merge policy.
- The six merges with a red required `ci-smoke` are all Dependabot changes of `pyproject.toml` only, and all six were reverted on `development`:
  - #2060 (`5c58f4112a`), #2059 (`f3dc8e17e0`), #2058 (`e209c2073b`): reverted by `6bee06cedb` (#2093). The `pyproject.toml` blob before `5c58f4112a` and at `6bee06cedb` is the same: `761001476f5750d6a70cf78686f87c6473ed028e`.
  - #2285 (`fbcccedc32`), #2286 (`4833a5a623`), #2287 (`588126a809`): reverted by `03ff1406a8`, `89ac2c937c`, `7712296013`. The blob at `9c7b55918a` and at `03ff1406a8` is the same: `80920ea0d29b7515d5d3d49b0058bfd53c24afa8`.
  - All four revert commits are ancestors of `277d417a70`.
  - Limit: a revert removes the effect on the code. It does not make the merges clean, and whether element 9 of R19 is satisfied stays with the Operator (finding V4-3).
- OPD-126 calls F02-14 tracked debt, but the EBH-5 decision register records its withdrawal (OD-AF-26 R5, OD-AF-35 O8). This waits for the Operator.

**Not decided** (the Operator answers each separately): row 28, A2-036 (H11 / DP-07, reconfirmation of the W5 signature session); row 29, A7-017 (confirmation of the seven HIST answers); row 30, A7-020 (publication of SIGN-6).

## 6. Consent to runs and publication

| Id | Subject | Decision |
|---|---|---|
| OPD-131 | Joint R20 run, one ENT-AUDIT run and one prod_q run (OPD-10) on the last candidate | Allowed through CI (`igx_gov ci-run`), once |
| OPD-132 | Broad LKW test run and the DUP-X semantic matrix | Allowed in the same CI run |
| OPD-133 | Publication of the EC changes on `development` | After ARCH-FREEZE closes, on the post-freeze path (`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`), by merge commit and not by squash, so that the evidence keeps its ancestry |

OD-ARCH-FREEZE-01 (acceptance and closure text) belongs to ARCH-FREEZE and is not decided here; EC only waits for it (A7-029).

## 7. Confirmation of three transcribed decisions (AF-PKG2-D01, D02, D07)

The ARCH-FREEZE decision register holds these three rows as a transcription of an Operator chat order of 2026-12-13, not as Operator-written text. The orchestrator therefore presented each with a recommendation and asked (Polish, verbatim):

> "Czy potwierdzasz D01, D02 i D07 zgodnie z rekomendacją?"

The Operator's answer in chat, 2026-12-26, verbatim:

> "Potwierdzam D01, D02 i D07 zgodnie z rekomendacją"

English translation: "Do you confirm D01, D02 and D07 as recommended?" / "I confirm D01, D02 and D07 as recommended."

| Id | Subject | Decision | Owner and reopening condition |
|---|---|---|---|
| OPD-134 | AF-PKG2-D01 (V4-R3, A4-031): a UAEP executor in a strict or production posture without a context engine or an LLM adapter | Confirmed: it refuses with `UAEPBlockedError`. The refusal is added at construction too; the run-time refusal stays. The laboratory posture keeps the skip. | Not a limitation. The rows close only when the refusal at construction and its negative test are delivered and checked. |
| OPD-135 | AF-PKG2-D02 (A4-040): direct `uvicorn.run` | Confirmed: strict-production paths use the hosted serving pattern. Development and example serving is a documented limitation. | Owner Operator. The question to the Operator named no separate reopening condition. |
| OPD-136 | AF-PKG2-D07 (A2-049): known miss of the restart/resume detector | Confirmed: accepted limitation; the detector scope is not widened. | Owner Operator. Reopen when the gap lets a real defect through. |

The ARCH-FREEZE register is not edited here; it belongs to that campaign.

## 8. Later decisions (OPD-137, OPD-138, OPD-139)

**OPD-137, one-time skip of two local lint gates (2026-12-27).** The freeze guard `test_npsc5e_final_recovery_plane_qualification_and_freeze.py` requires `intergrax/runtime/long_running/partial_results.py` to stay byte-identical to its frozen baseline; the lint rules reject those bytes. The orchestrator presented three options (one-time skip, permanent lint exception, keep the changed file) and recommended the first. The Operator ran the command personally: commit `9b0301131ea2100701a66a23053a22f5b57c2f96` and its push, with `INTERGRAX_SKIP_PRE_COMMIT_GATE` and `INTERGRAX_SKIP_PUSH_GATE` set for that command only. The commit contains only this file, and its bytes equal `277d417a70`. No agent set a skip variable. The skip is no precedent and is stated wherever bypassed gates are assessed (R19).

**OPD-138, sanctioned physical redrive, findings F1 (MEDIUM) and F2 (LOW) of `ECS-S5-42/INDEPENDENT_DELTA_TSH.md` (2026-12-27).** Question (Polish, verbatim):

> "Czy przyjmujesz F1 i F2 jako ograniczenie z obowiązkową naprawą przed pierwszym użyciem tej funkcji?"

The Operator's answer in chat, verbatim:

> "Przyjmuję ograniczenie"

English translation: "Do you accept F1 and F2 as a limitation with a mandatory repair before the first use of this function?" / "I accept the limitation."

| Id | Subject | Decision | Owner and reopening condition |
|---|---|---|---|
| OPD-137 | `partial_results.py` restored to its frozen bytes | One-time skip of the local pre-commit and pre-push lint gates, run by the Operator. | Not a limitation. |
| OPD-138 | An interrupted sanctioned redrive can lose the trace of the first attempt, so the operation may run a second time | Accepted limitation. A text search of `intergrax`, `agents`, `applications` and `scripts` found no caller of `invoke_sanctioned_physical_redrive`. | Owner Operator. Reopen, and repair F1 and F2, before the first product use of that function. |

**OPD-139, one more member of the COMPAT-X shim delta (2026-12-27).** PR 2357 (`120b41a11f`) added `intergrax/tools/providers/rag/run_tenant.py`, which the scanner reports because it imports `invocation_wiring_adapter`. Question (Polish, verbatim):

> "Czy zatwierdzasz `intergrax/tools/providers/rag/run_tenant.py` jako 29. pozycję listy, pod warunkiem niezależnego potwierdzenia klasyfikacji?"

The Operator's answer in chat, verbatim:

> "Zatwierdzam run_tenant.py zgodnie z rekomendacją"

English translation: "Do you approve `intergrax/tools/providers/rag/run_tenant.py` as the 29th item of the list, on condition that the classification is independently confirmed?" / "I approve run_tenant.py in line with the recommendation."

| Id | Subject | Decision | Condition |
|---|---|---|---|
| OPD-139 | `intergrax/tools/providers/rag/run_tenant.py` as the 29th added member of the reviewed list in ECS-S2-01 (29 added, two removed) | Approved by name, conditionally; no other path is approved. | An independent reader confirms the class `TRANSLATION_ONLY` as a heuristic hit, not a compatibility shim. Until the confirmation is recorded in `ECS-S2-01/`, the approval has no effect. |

## 9. Decisions of 2026-12-31 (OPD-140, OPD-141, OPD-142)

The orchestrator reported that the campaign was stopped, described the Docker consent in full, and named "the exceptions for S1-16 and rows 28 to 30" among the other open decisions. The Operator's answer in chat, 2026-12-31, verbatim:

> "Wyrażam wszystkie niezbędne zgody, by prowadzić dalej ją roadmapę autonomicznie."

English translation: "I give all the consents necessary to carry the roadmap on autonomously."

**How it is read.** The answer is general. The orchestrator applies it only to questions that had already been put to the Operator with a recommendation, and in the recommended form. The Operator did not answer them one by one; a later word of the Operator overrides this reading.

| Id | Subject | Decision | Condition, owner and reopening |
|---|---|---|---|
| OPD-140 | Renewal of OPD-01 for ECS-S5-34 | Local Docker only, with the PostgreSQL 16.6 and RabbitMQ 3.13 images already on the disk; the one-hour WL-7 once; no 4 h test. At the end the two test containers and their data are removed, including the leftovers of 2026-12-14. | No other image, vendor, service or host; nothing is pulled. Containers of other projects are not touched. The run does not compete with local ARCH-FREEZE runs. |
| OPD-141 | R19 element 9 for ECS-S1-16 | These exceptions are accepted, listed and not called clean: the 14 merges of OPD-127, the one-time skip of OPD-137, and pull request 2357 (merged with `held-path-freeze` red). | Valid only when the final CI is green. The range is the history reachable from the candidate `6a7888927e` assessed in `ECS-S1-16/INDEPENDENT_STATEMENT_V4_DELTA.md`. Later exceptions are not covered, among them the six dependency merges of 2026-12-31 (2294, 2295, 2382, 2383, 2384, 2408). |
| OPD-142 | Tool tenant and selector gaps still partly or fully open in `ECS-S5-42/TOOL_SELECTOR_RULING_2.md` (none reachable on the shipped hosts in their default configuration) | Accepted limitation. | Owner Operator. Reopen, and repair the tool, before it is first enabled on any host that serves more than one tenant. |

**Not decided by this answer:** rows 28, 29 and 30, which need the Operator's own confirmation or signature; the process root that activates the lifecycle in a container (FIXE-CONTAINER-ENTRY) and the dashboard reads (FIXD-H5); any full CI dispatch, for which the Operator asked to be told first; anything owned by ARCH-FREEZE. The open findings FIXGH-H1, H2, I3, I5 and FIXJ-J1 are repaired, not accepted.

## 10. Decisions of 2027-01-01 (OPD-143 to OPD-147)

ARCH-FREEZE was formally closed on 2027-01-01. The orchestrator put five numbered recommendations to the Operator and asked (Polish, verbatim): "Czy przyjmujesz rekomendacje 1–5?" The Operator's answer in chat, 2027-01-01, verbatim:

> "Przyjmuję rekomendacje dotyczące publikacji, pełnego CI i Dockera"

English translation: "I accept the recommendations concerning publication, full CI and Docker." Points 1 to 3 concerned publication, point 4 full CI, point 5 Docker, so the answer covers all five as worded below.

| Id | Subject | Decision | Condition and limit |
|---|---|---|---|
| OPD-143 | Held-path phase | Change `phase` in `held_path_freeze.v1.json` from `FREEZE_HOLD` to `POST_FREEZE`. | Only in the publication pull request and only after the consolidated qualification. |
| OPD-144 | Identity rule from `M3` (`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md` lines 541, 565, 574) | A path covered by an approved held-path exception is not a violation of the rule. `M3` stays unchanged. | The measured differences were 342 paths on the candidate and 9 on `development`. Paths outside an approved exception and outside the EBH-7 allowlist stay violations. No gate is weakened by this decision. |
| OPD-145 | Architecture reopen | The ten reopen records `PUBLICATION/ARCHITECTURE_REOPEN_DRAFT_*.md` are approved: the ten changed areas are reopened for requalification. There is no re-freeze of the whole. | The exception records HPX-0001 to HPX-0013 are **not** approved by this answer. They go to the Operator separately, with their evidence. An area beyond the ten needs a new decision. |
| OPD-146 | Full CI (answers the standing rule of 2026-12-27) | One set of runs on the final candidate: the profiles `full` and `enterprise`, once each. After repairs only the affected tests are run again. | No further full run without a new consent. |
| OPD-147 | Docker, one local session of about three hours | The PostgreSQL 16.6 and RabbitMQ 3.13 images already on the disk. Scope: the two new cases of `ECS-S5-34/V4H_RECORD.md` and one repetition of the one-hour WL-7. | The conditions of OPD-140 apply: nothing is pulled, no other image, vendor, service or host, no 4 h test, containers of other projects are not touched, and the test containers and their data are removed at the end. |

## 11. Decisions of 2027-01-02 (OPD-148 to OPD-157)

On 2027-01-01 the orchestrator put ten numbered recommendations to the Operator and asked (Polish, verbatim): "Czy przyjmujesz rekomendacje 1–10?" On 2027-01-02 it reminded the Operator that this list still waited. The Operator's answer in chat, 2027-01-02, verbatim:

> "zastosuj rekomendowane odpowiedzi"

English translation: "apply the recommended answers." It is read as the acceptance of all ten recommendations as they were put, and of nothing else. "Row" names the question in `ECS-S5-42/OPERATOR_QUESTIONS.md` at `9aac1dbd1a93c21da423050f6a6a1cb20f6172fe`; the reopening condition of an accepted limitation is the one stated in that row. The owner of every accepted limitation is the Operator (OPD-03).

| Id | Point | Row | Decision | Condition and limit |
|---|---|---|---|---|
| OPD-148 | 1 | A18 | ENT-AUDIT runs once as a separate CI job. `prod_q`, the Local Workspace tests and DUP-X run once locally, one directory at a time. | On the final candidate. Adds to OPD-131, OPD-132 and OPD-146; no other CI run is allowed by it. |
| OPD-149 | 2 | A20 | The three `pdc_x` nodes (KR-31), the ext4 node and the two EBH-7 nodes do not count against the campaign. | Each is shown openly as red in the joint record, never as passed. Any other red node counts. |
| OPD-150 | 3 | A1 | Accepted limitation: the durable task queue has no admission limit. | Reopening condition of the row. |
| OPD-151 | 4 | A4 | Accepted for publication: the governance audit trail of the shipped hosts is in memory and is lost at restart. | A durable trail is required before a deployment that needs it. |
| OPD-152 | 5 | A2, A5, A6 | Accepted limitations: old Kafka messages, the incomplete scheduler report and the other limits of row A2; the remaining DynamoDB behaviour; the PostgreSQL cases and timeouts of row A6. | Reopening conditions of the rows. |
| OPD-153 | 6 | A7, A8, A9 | The performance evidence is sufficient: Celery in the WL-6 evidence, old runs without an environment description, no RabbitMQ exhaustion case. | Celery is evidence only, not a product dependency. |
| OPD-154 | 7 | A10 | The surfaces without a verdict get one joint independent review on the final candidate. | One review, not one per surface. It gives no status by itself. |
| OPD-155 | 8 | A11 | The change of the COMPAT-X classifier is authorised. | No check is weakened. |
| OPD-156 | 9 | A21 | Accepted: the images of the legal, research, dispute_sim and governed_contractor hosts start a placeholder. | Repair before the first deployment; until then the images are not deployable. |
| OPD-157 | 10 | A22 | Accepted for local use only: the Local Workspace host without login takes the identity from the request body. | The host is not exposed to a network in that mode. |

Not covered by this answer: rows A14, A19 and A24, the findings of `ECS-S5-42/INDEPENDENT_DELTA_FIXAC.md`, every row of list B, and the exception records of the campaign, which go to the Operator separately with their evidence.
