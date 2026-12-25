# AFS-W7-05-P96: semantic-authority conflict review for FRZ-DOC-02 at the M3 candidate

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).
Subject: M3 candidate `9d91c8120c83b6de36e1d7f164f78e351ee97002`. Review date: 2026-12-24.

Status: evidence record only. It rates no row, changes no status and fixes no document. All `path:line`
citations are read at the candidate with `git show <candidate>:<path>`. `[...]` marks text left out of a quote.

Path shorthands: `ARCH/` = `docs/project/architecture/`, `PLANS/` = `docs/project/maintainers/plans/`,
`QUAL/` = `docs/project/maintainers/qualification/`.

## 1. Row requirement

`QUAL/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:299`:

> `| FRZ-DOC-02 | Documentation / canon | no conflicting semantic authority | EBH-6, ARCH-FREEZE | OPEN | — |`

Same checklist, line 17:

> **FRZ criterion references semantic authorities. It does not redefine them.** If a freeze criterion conflicts with domain semantic authority: **STOP** and reconcile before proceeding.

`QUAL/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:190`:

> `| FRZ-DOC-02 | OPEN | Documentation / canon | EBH-6, ARCH-FREEZE | tier+ENT manifest | GOVERNANCE | — | Missing independent PASS @ freeze SHA | T-B3-DOC | ENT-A / stage pytest | ECAP+stage B6 | Operator promotion | Close via audit+promotion | DOCUMENTATION_RECONCILIATION;QUALIFICATION_REQUIRED |`

The same matrix, line 562 (Appendix A), names the known patch conflicts: A4-011, A4-021, PDC-D4-R019,
D6-R021, D6-R025 and "D5-R016 lineage". `QUAL/platform_domain_completeness/PDC_FRZ_COVERAGE_MATRIX.md:63`
maps PDC-D4-R019, PDC-D5-R016, PDC-D6-R021 and PDC-D6-R025 to FRZ-DOC-02. Those six are the finding set.

## 2. Canon list

"Canon" here means the documents that the repository itself names as authoritative for a subject.

| Document | Source line that makes it authoritative |
|---|---|
| `docs/project/technical/DOCUMENTATION_MAP.md` (navigation only) | `:3` "does **not** duplicate canon content; it routes to the authoritative source per topic"; `:111` "**One source of truth per topic.** Canonical platform and cross-cutting documentation lives under `docs/project/`" |
| Domain architecture hubs `ARCH/<DOMAIN>.md` | `DOCUMENTATION_MAP.md:34` "Domain architecture canon" |
| `ARCH/PLATFORM_FOUNDATION.md` | `:12` "The four-tier model and dependency rules are **canonical** in this hub"; `:308` "single authoritative statement of the layer rules" |
| `docs/project/technical/guides/SYSTEM_INVARIANTS.md` | `:12` "This document is the **single cross-layer authority**"; `PLATFORM_FOUNDATION.md:312` |
| `ARCH/DECISION_SYSTEM.md`, `ARCH/DECISION_VERIFICATION.md` | `DECISION_SYSTEM.md:11` "**CURRENT decision authority = Decision System**"; `DOCUMENTATION_MAP.md:79` |
| `ARCH/SECURITY_ARCHITECTURE.md` (index over owner documents) | `DOCUMENTATION_MAP.md:22`; `SECURITY_ARCHITECTURE.md:10` "Where it differs from an owner document listed in section 2, the owner document wins." |
| `ARCH/UNIFIED_EXECUTION_ARCHITECTURE.md`, `ARCH/UNIFIED_EXECUTION_RUNTIME.md` | `DOCUMENTATION_MAP.md:62` |
| Roadmap `PLANS/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (stage status) | `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` "Document roles" table: "What / when / current program status (closure SSOT)" |
| Freeze checklist (what must be proven; FRZ row status) | the same "Document roles" table |

## 3. Findings

| Finding | Subject | Outcome |
|---|---|---|
| PDC-D4-R019 | sandbox isolation wording | RESOLVED AT THE CANDIDATE |
| PDC-D6-R025 | certification labels | RESOLVED AT THE CANDIDATE |
| EQOA-A4-011 | layer-rule ownership; enforcement status | RESOLVED AT THE CANDIDATE |
| EQOA-A4-021 | MCP stage status | RESOLVED AT THE CANDIDATE |
| PDC-D5-R016 | Critic legacy marker and authority | STILL CONFLICTING |
| PDC-D6-R021 | security architecture pair; IDENTITY_TRUST link | RESOLVED AT THE CANDIDATE |

### 3.1 EQOA-A4-011

Finding (`QUAL/enterprise_quality_oversight/campaign_a/FINDINGS_REGISTER.md:99`): "Layer-boundary owner doc
reports enforcement open and TL-FIX-A PLANNED while EBH-3/4/6/7 are closed; layer-rule ownership split
across three docs". Documents named: `ARCH/PLATFORM_FOUNDATION.md`, its plan,
`docs/project/maintainers/architecture/LAYER_BOUNDARY_HARDENING.md`, `ARCH/DEPENDENCY_OWNERSHIP.md`.

Ownership part:

- `PLATFORM_FOUNDATION.md:308`: "this section is the single authoritative statement of the layer rules and
  allowed dependency directions. [...] [`LAYER_BOUNDARY_HARDENING.md`] records the HARDENING-3
  contracts/runtime fixes and [`DEPENDENCY_OWNERSHIP.md`] classifies package dependencies; neither restates
  the layer rules."
- `LAYER_BOUNDARY_HARDENING.md:3`: "The tier layer rules (Tier-0..3 import direction) are stated once, in
  [`PLATFORM_FOUNDATION.md`]; this document does not restate them."

For the auditor: `LAYER_BOUNDARY_HARDENING.md:18` still reads "`intergrax/runtime` implements ports and may
import contracts only." Read alone, this is narrower than `PLATFORM_FOUNDATION.md:303` ("Higher tiers import
lower tiers only."). The line-3 scope statement limits the document to contracts/runtime and names
`PLATFORM_FOUNDATION.md` as the authority; the finding is rated on that explicit delegation.

Status part:

- `PLATFORM_FOUNDATION.md:102`: "current gate status: [Dependency Direction], acceptance: FRZ-BND family,
  open until independent PASS at the freeze SHA".
- `PLATFORM_FOUNDATION.md:352`: "**Not implemented** by audit persistence [...]. Implementation state of the
  closed-world tier gate: `scripts/maintenance/check_closed_world_tier_gate.py` [...]; certification stays
  with the FRZ-BND rows, not claimed here."
- `PLANS/PLATFORM_FOUNDATION.md:118` and `:171`: "**Status:** `PLANNED`".
- Checklist lines 120-125: FRZ-BND-01..06 are `OPEN`. Roadmap `:2108` (EBH-4): "**Not global FRZ closure.**"

"Enforcement open" agrees with the open FRZ-BND rows, and the closed EBH stages do not claim those rows. The
hub does not state that the TL-FIX-A block is done, so it does not state the opposite of the plan's `PLANNED`.
The hub records that one TL-FIX-A gate exists while the plan block reads `PLANNED`; this review reports that
and does not interpret it.

Related record: OD-AF-35 ruling O1 (`QUAL/arch_freeze_program/operator_decisions/OD-AF-35-W7-REAUDIT-GAP-RULINGS-2026-12-20.md:46`)
accepts the split ownership as design; the `PLATFORM_FOUNDATION.md:308` wording it asked for is present.

### 3.2 EQOA-A4-021

Finding (`FINDINGS_REGISTER.md:200`): "MCP_SERVER.md architecture/plan header says 'stage not CLOSED, P6 in
progress' while the roadmap records MCP-SERVER-X CLOSED (published, scoped)".

- `docs/project/capabilities/architecture/MCP_SERVER.md:3`: "**Status:** see the roadmap row `MCP-SERVER-X`
  (stage table and ledger), which decides stage status. [...] The earlier text of this line (P6 in progress,
  stage not CLOSED) is superseded."
- Roadmap `PLANS/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:670`: MCP-SERVER-X `CLOSED [...] PUBLISHED`.

`docs/project/capabilities/plan/MCP_SERVER.md:3` delegates to the roadmap in the same way; its wave table
(`:8-14`) is marked as a historical hand-off. Closing record:
`QUAL/AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md:81` (includes A4-021, merge #605).

### 3.3 PDC-D5-R016

Finding (`QUAL/platform_domain_completeness/PDC_DOMAIN_REQUIREMENTS_MATRIX.md:120`): "CRITIC_VERIFICATION
findings are legacy lineage; canonical authority is DECISION_SYSTEM". Gap register test (`:165`): "audit
findings re-dispositioned as legacy".

What agrees: `ARCH/CRITIC_VERIFICATION.md:3` "**LEGACY / HISTORICAL — not current decision authority.**";
`ARCH/intergrax_runtime_architecture.md:123` marks the pair legacy; `PLANS/CRITIC_VERIFICATION.md:11` "this
domain is **LEGACY / HISTORICAL** [...] Open critic findings in this plan are **legacy lineage only**".

What still conflicts, inside the plan document that carries the reconciliation note:

- `PLANS/CRITIC_VERIFICATION.md:8`: "This plan hub remains for **CURRENT CVL implementation** and open
  Protocol v2 findings **migrated** to DS-* IDs"
- `ARCH/DECISION_SYSTEM.md:11`: "**CURRENT decision authority = Decision System**; Critic runtime
  **retired**"

The same subject also stands in other canon documents, listed as NC-1 in section 7. No record that closes
the line-8 text was found. `QUAL/platform_domain_completeness/PDC_P7_D5_AUDIT_REPORT.md:49` passes the row on
the reconciliation note being present; it does not decide line 8.

### 3.4 PDC-D6-R021

Finding (matrix `:143`): "Consolidated security architecture and threat model (no doc pair; broken
IDENTITY_TRUST.md link)".

- Pair: `ARCH/SECURITY_ARCHITECTURE.md` and its satellite `SECURITY_ARCHITECTURE_D1_D8.md` exist and are
  routed from `DOCUMENTATION_MAP.md:22`. `SECURITY_ARCHITECTURE.md:10`: "Authority | None new. [...] Where it
  differs from an owner document [...], the owner document wins."
- Link: `SECURITY_ARCHITECTURE.md:49`: "The hub documents under `docs/project/architecture/` link to the audit
  path and resolve". Checked: no `](IDENTITY_TRUST.md` link target is left under `docs/project/architecture/`
  or `docs/project/technical/`; for example `ARCH/TIER3_APPLICATION_ENVIRONMENT.md:226` links
  `../../audit_results/2026-08-18/IDENTITY_TRUST.md`, which exists.

`QUAL/arch_freeze_program/w7_records/AFS_W7_D2_05_PRD_REG_CMP_DOC_TEN_RECORD.md:88` records the link part as
"not addressed" and `OPEN - D`. That sentence describes an earlier tree; at the candidate the link resolves.

## 4. PDC-D4-R019 (sandbox isolation wording)

Finding (matrix `:104`): "Sandbox/shadow app isolation is not a universal production guarantee; plan marks
APP-CON-8 Done". Gap register test (`:164`): "bounded claim stated consistently in arch + plan". The D4 audit
(`QUAL/iiac_evidence/PDC-X/D4/iiac_audit_d4_findings.json`, F-D4-09) found the bound in the architecture and
the main plan row but not in the satellite plan rows 11, 12 and 60.

Texts at the candidate:

- `ARCH/TIER3_APPLICATION_ENVIRONMENT.md:271`: "Partial - real `SandboxSessionManager` /
  `ShadowWorkspaceManager` when profile enables; not a universal production isolation guarantee"; `:565`:
  "Partial - code-exec isolation path; not universal prod guarantee".
- `PLANS/TIER3_APPLICATION_ENVIRONMENT.md:71-74`: "APP-CON-8 shadow/sandbox cleanup + APP-PROD-8 - **Done**
  (scope: lifecycle wiring/cleanup only; sandbox/shadow remain "not a universal production isolation
  guarantee" per the architecture - PDC-X reconciliation PDC-D4-R019, 2026-11-12)".
- `PLANS/satellites/TIER3_APPLICATION_ENVIRONMENT_embedded_detail.md:11`, `:12`, `:60`: "**Done** *(lifecycle
  wiring only; not a universal production isolation guarantee, see the architecture)*".

No document checked on this subject states a universal guarantee: `ARCH/CODE_CRAFT.md:247` ("not a full
production security boundary"), `ARCH/PLATFORM_PLUGINS.md:800` ("no sandbox guarantee for PEP surfaces"),
`ARCH/SECURITY_ARCHITECTURE.md:43` (provider guarantees not covered).
`PLANS/satellites/TIER3_APPLICATION_ENVIRONMENT_implementation_history.md:79-80` marks the wiring rows
H-APP.3.4/3.5 `Done` without the bound; those rows claim wiring, not isolation.

Closing record: `AFS_W7_D2_05_PRD_REG_CMP_DOC_TEN_RECORD.md` section 5.2 records that the satellite rows carry
the bound, and leaves the matrix status for the independent audit (`OPEN - D`). It records the fix but does not
itself close the matrix row; the outcome below rests on the texts.

Outcome: **RESOLVED AT THE CANDIDATE**.

## 5. PDC-D6-R025 (certification-label contradiction)

Finding (matrix `:147`): "HARNESS-FINAL 'ENTERPRISE QUALIFIED' for plugin trust/secrets/security contradicts
FRZ-SEC OPEN". Gap register test (`:169`): "scoped wording reconciled".

Texts at the candidate:

- `QUAL/HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:81`: "| Z Enterprise security | tenant + sandbox |
  threat-bounded claims | [...] | **ENTERPRISE QUALIFIED** |" (rows D `:59` and Q `:72` carry the same label).
- Same document, `:85`: "the **ENTERPRISE QUALIFIED** label on rows **D Plugin trust**, **Q Secrets** and
  **Z Enterprise security** is scoped to the HARNESS-FINAL invariant scope of this certification only. It is
  not a global security qualification: **FRZ-SEC-01..10 remain OPEN**".
- Checklist `:225-234`: FRZ-SEC-01..10 are `OPEN`.

The note and the checklist agree. Trace: `QUAL/platform_domain_completeness/PDC_P7_D6_AUDIT_REPORT.md:151`
records "R025 HARNESS-FINAL wording | PASS | Scoped note added under the table [...], FRZ-SEC OPEN stated".

For the auditor: `QUAL/arch_freeze_program/w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md:11-14` restates the
`ENTERPRISE QUALIFIED` labels as "carried forward" and, on the lines read, does not repeat the security scope
note. That file states it is not a certification (`:6-7`) and names the source record (`:7-9`).

Outcome: **RESOLVED AT THE CANDIDATE**.

## 6. Pairs checked

The check for a pair: one document names the other as authority, or the statements agree. The list is bounded
to the subjects of the findings.

| Subject | Pair | Result |
|---|---|---|
| Layer rules | PLATFORM_FOUNDATION `:303-308` / LAYER_BOUNDARY_HARDENING `:3` | names authority (see the note on `:18`, section 3.1) |
| Layer rules | PLATFORM_FOUNDATION / DEPENDENCY_OWNERSHIP `:3` | names authority |
| Layer rules | PLATFORM_FOUNDATION `:303-308` / AGENTS.md hard boundaries | agree; `:308` names AGENTS.md an excerpt |
| Layer rules | PLATFORM_FOUNDATION / SYSTEM_INVARIANTS `:46-57` | agree; canon cited |
| Layer rules | PLATFORM_FOUNDATION / its satellite `PLATFORM_FOUNDATION_extended_depth.md:890-893` | agree |
| Sandbox isolation | TIER3 architecture / TIER3 plan and satellite plan | agree (section 4) |
| Sandbox isolation | TIER3 architecture / CODE_CRAFT, PLATFORM_PLUGINS, SECURITY_ARCHITECTURE | agree |
| Certification labels | HARNESS-FINAL certification `:85` / freeze checklist | agree (section 5) |
| Certification labels | UNIFIED_EXECUTION_ARCHITECTURE `:33` and RUNTIME `:16` / checklist `:155-161` | agree (FRZ-EXE-01..07 `PASS`; `:16` states the scope) |
| Stage status | MCP_SERVER architecture and plan / roadmap | names authority (section 3.2) |
| Stage status | PLATFORM_FOUNDATION hub and plan / checklist and roadmap | see section 3.1 |
| Legacy markers | CRITIC_VERIFICATION hub / runtime hub / DECISION_SYSTEM | agree |
| Legacy markers | CRITIC_VERIFICATION plan and other hubs / DECISION_SYSTEM | **do not agree** (sections 3.3 and 7) |
| Security authority | SECURITY_ARCHITECTURE / its owner documents | names authority (`:10`); owner contents not compared |

Not counted: `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:17` reads "GOV-X2 — **CURRENT / NOT ENTERED**" while
roadmap `:2119` records GOV-X2 closed. The certification is a dated record bound to `START_HEAD 7bf97076`
(`:5`), not a document of the canon list.

## 7. New conflicts on the same subjects (recorded, not fixed)

### NC-1: the Critic is still stated as CURRENT (legacy markers): STILL CONFLICTING

Authority side: `ARCH/DECISION_SYSTEM.md:11` "Critic runtime **retired** (historical snapshot only in
[`CRITIC_VERIFICATION.md`])"; `ARCH/DECISION_VERIFICATION.md:11` "legacy Critic verification runtime
**retired** (DS-MIG-04)".

Other side:

- `ARCH/PLATFORM_FOUNDATION.md:290`: "**CURRENT:** Critic"
- `ARCH/REASONING_AND_COGNITION.md:49`: "**CURRENT:** Critic verifies outputs and trajectory"
- `ARCH/NEXUS_EXECUTION_FLOW.md:827`: "semantic completion (critic, HITL) is profile-driven - **CURRENT:**
  [`CRITIC_VERIFICATION.md`]"
- `ARCH/RELIABILITY_FAILURE_AND_HITL.md:524`: "**CURRENT:** [`CRITIC_VERIFICATION.md`] · **TARGET:**
  [`DECISION_SYSTEM.md`]"
- `ARCH/assets/decision-system-flagship-dark.svg:54` (embedded by `DECISION_SYSTEM.md:99-107`; the light
  variant carries the same text): "TARGET ARCHITECTURE — implementation pending; Critic path is CURRENT
  production snapshot"

## 8. Limits of the method

- The review is bounded to the subjects of the six known findings (layer rules, sandbox isolation,
  certification labels, stage status, legacy markers, the security pair and link). It is not a search for new
  subjects and not a canon-wide comparison of every document pair.
- Searches were text searches (`git grep`) over selected terms. A conflict worded differently can be missed.
- Only documents were compared. No code behaviour was qualified and no test was run.
- Images were read only as SVG text where a search hit them. `docs/audit_results/` is not treated as canon.
- One producer, no independent check; the outcomes are inputs for the independent row audit.

## 9. Counts by outcome

Known findings (6):

| Outcome | Count |
|---|---|
| RESOLVED AT THE CANDIDATE | 5 (A4-011, A4-021, PDC-D4-R019, PDC-D6-R021, PDC-D6-R025) |
| STILL CONFLICTING | 1 (PDC-D5-R016) |
| CLOSED BY RECORD | 0 |
| NOT ESTABLISHED | 0 |

New conflicts on the same subjects: 1 (NC-1, STILL CONFLICTING).
