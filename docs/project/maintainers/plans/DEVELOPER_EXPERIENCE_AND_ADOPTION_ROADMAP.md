# INTERGRAX - DEVELOPER EXPERIENCE & ADOPTION - Master Roadmap

**Revision:** v1.0 - approved by the Project Owner. **Program priority:** P0, entry task DXA-01.

## 1. Mission

Enable external users to understand, evaluate and experience the value of Intergrax through a low-friction public
documentation and onboarding journey. Position Intergrax as a governed AI operating layer rather than another generic
agent framework.

## 2. Business objective

External adoption is limited. Repeated external feedback reports that there is no quick start near the top, so a
visitor must read the whole page to learn how to run the project. This is an anecdotal reported signal, not verified
user research. The README prioritizes architecture, capabilities and evidence over onboarding.

The objective is not aesthetics or stars. It is to make the public repository a compelling, understandable,
technically honest and actionable entry point for developers, architects, engineering leaders, evaluators and
partners, while preserving architectural identity, intellectual property, evidence standards and technical integrity.

## 3. Program targets

These are **design targets, not verified claims**. Unverified duration targets must never be advertised as achieved
results.

| Target | Design value |
|--------|--------------|
| Understand the project and locate the primary onboarding route | 30 seconds |
| Experience a compelling demonstration | 60 seconds |
| Run a lightweight demonstration on a defined prepared environment | 5 minutes |
| Complete a fuller supported product example on a defined prepared environment | 15 minutes |
| Successful onboarding in the defined validation cohort | >= 90% |
| External testers during adoption validation | >= 10 |

Timing categories are reported separately and never merged into one figure:

| Category | Meaning |
|----------|---------|
| Cold bootstrap time | Time from an unprepared state to a working first run |
| Dependency installation | Time spent installing tooling and packages |
| Downloads | Time spent downloading images, models and other artifacts |
| Warm execution | Time of a run when dependencies and artifacts are already present |
| User interaction time | Time the person spends reading, typing and deciding |

## 4. Waves and tasks

### W0 - Analysis & Strategy

| Task | Priority | Scope | Acceptance |
|------|----------|-------|------------|
| DXA-01 First Impression Audit | P0 | Register the canonical roadmap, establish a reproducible baseline, benchmark comparable public repositories, identify onboarding barriers, produce actionable inputs for positioning and README redesign. | Evidence-backed findings, independent review, canonical roadmap and audit artifact published to `development`. |
| DXA-02 Positioning & Messaging | P0 | Define primary audiences, category positioning, value proposition, concise tagline, differentiators, messaging hierarchy and evidence-backed public claims. | Approved positioning usable directly in public documentation, without unsupported superiority or production-readiness claims. |

### W1 - README & First Impression

| Task | Priority | Scope | Acceptance |
|------|----------|-------|------------|
| DXA-03 README Redesign | P0 | Redesign the root README as the public landing page. Primary Quick Start within the first 30-40 source lines with validated rendered visibility. Purpose, current capabilities, evaluation conditions and next action immediately understandable. Preserve important architectural information in canonical linked documentation. Publish the first improved README without waiting for later demonstrations. | Validated rendered README, truthful claims, valid links, actionable onboarding, correct licensing disclosure. |
| DXA-04 Visual Experience | P0 | Visual identity, hierarchy, banner, diagram selection, light/dark compatibility, mobile readability, image size; reuse existing assets where suitable. | Coherent, accessible presentation verified in actual GitHub rendering. |
| DXA-05 Public Documentation Journey | P0 | Navigation around reader intent: Try, Build, Understand, Explore Evidence, Collaborate. Resolve contradictory instructions, obsolete branch references, redundant content and broken links. | Coherent navigation with one primary onboarding route and clearly differentiated secondary routes. |

### W2 - Developer Onboarding

| Task | Priority | Scope | Acceptance |
|------|----------|-------|------------|
| DXA-06 Evaluation Accessibility | P0 | Resolve legal and practical accessibility of local evaluation. Present options preserving proprietary ownership, including restricted evaluation permission and the existing permission-request model. Identify consistency requirements across LICENSE, README, Quick Starts and documentation notices. | Explicit Project Owner decision, appropriate legal review for changed licensing terms, consistent documentation. Licence rights are not modified without separate authorization. |
| DXA-07 Quick Start Qualification | P0 | Qualify the existing LKW and Builder Quick Start paths against the current supported environment: prerequisites, dependency installation, commands, actual execution, error handling, reruns, shutdown, cleanup, elapsed time. Record Windows, Linux and macOS results separately. No platform qualification claim for operating systems not actually tested. | Reproducible documented results and corrected onboarding defects within authorized scope. |
| DXA-08 Lightweight Quick Start | P0 | Minimal demonstration using genuine Intergrax mechanisms. Target minimal dependencies, one launch command, no external API keys, no large model downloads and no full infrastructure stack where technically feasible. Deterministic model inputs only when explicitly disclosed. Platform behavior is not simulated and presented as actual runtime functionality. | Independently reproducible, technically honest demonstration with measurable execution results and a clear value proposition. |

### W3 - WOW Experience

| Task | Priority | Scope | Acceptance |
|------|----------|-------|------------|
| DXA-09 Flagship WOW Scenario | P1 | Select and present a technically convincing flagship scenario using real, accepted Intergrax evidence. Preferred: Indirect Prompt Injection with Governed Action Prevention. Alternatives: AI Incident Investigation with Independent Verification, or Verified Product Identification. Coordinate with existing scenario owners; do not duplicate their implementation. | Accepted scenario evidence, reproducible execution, clear problem/failure-risk narrative and demonstrated value. |
| DXA-10 Interactive Playground | P1 | Accessible interactive demonstration or an explicitly approved alternative. Prefer genuine runtime behavior with bounded synthetic inputs. Any hosted execution needs separate security, cost, licensing and operational approval as applicable. | Independently verified user interaction demonstrating a real governed mechanism, or an approved alternative meeting the same experience objective. |
| DXA-11 Video & Animated Demo | P1 | Genuine recorded demonstration material. Targets: 15-30 s README animation; 60-90 s flagship demonstration; 3-5 min technical walkthrough where justified. | Published material reflects actual system behavior and its verified limitations. |

### W4 - Discoverability & Adoption

| Task | Priority | Scope | Acceptance |
|------|----------|-------|------------|
| DXA-12 Discoverability & Community | P1 | Repository metadata, topics, social preview, release presentation, feedback routes, community materials, partner engagement. External publishing and GitHub settings changes require applicable authority. No artificial stars, spam, purchased traffic or fabricated feedback. | Coherent public presentation and approved organic discovery channels. |
| DXA-13 Adoption Validation & Metrics | P1 | Privacy-respecting measurement and feedback mechanism. Track stars, forks, repository traffic, clones, onboarding discoverability, onboarding success, actual execution time and external qualitative feedback. Targets: >= 10 external testers and >= 90% successful onboarding within a defined cohort. Report observation windows after 7, 14, 30, 60 and 90 days following the improved public presentation. Distinguish correlation from attribution; do not infer individual conversion funnels from aggregate GitHub traffic. | Actual measurement baseline, documented user validation and a prioritized evidence-driven improvement backlog. |

## 5. Dependencies and delivery rules

- DXA-01 precedes DXA-02. DXA-02 precedes the final positioning used in DXA-03.
- DXA-03 delivers an early public improvement using existing supported paths; it does not wait for all W2 and W3
  deliverables.
- DXA-04 and DXA-05 refine the public experience without invalidating the earlier improvement.
- DXA-06 is a mandatory dependency for any expansion of public execution rights. Until DXA-06 is resolved, all public
  onboarding honors the existing LICENSE.
- Measurement collection begins during DXA-01 wherever data is already available.
- DXA-07 and DXA-08 establish reproducible onboarding capabilities.
- DXA-09 depends on genuine accepted evidence from existing scenario owners.
- DXA-10 and DXA-11 must not present unverified scenario behavior as an achieved capability.
- DXA-12 may improve approved documentation and discovery materials incrementally.
- DXA-13 consolidates actual adoption evidence.
- Later-stage work must not block publication of independently useful earlier improvements.

## 6. Status vocabulary

| Status | Definition |
|--------|------------|
| PLANNED | Scoped but not started. |
| IN_PROGRESS | Work has started and is not yet complete. |
| IMPLEMENTED | The deliverable exists; verification has not yet concluded. |
| VERIFIED | The deliverable has been checked against its acceptance conditions; publication may still be pending. |
| COMPLETE | All applicable acceptance conditions are met and publication is verified. An unmerged PR is never COMPLETE. |
| PARTIAL | Some, not all, acceptance conditions are met; the remainder is recorded. |
| BLOCKED | Progress is prevented by a recorded external dependency or decision. |
| FAILED | The acceptance conditions were evaluated and not met, with no remaining path inside the current scope. |

Implementation, verification and publication are tracked in separate columns. COMPLETE requires all applicable
acceptance conditions and verified publication.

## 7. Status register

| Task | Implementation | Verification | Publication | Overall |
|------|----------------|--------------|-------------|---------|
| DXA-01 First Impression Audit | COMPLETE | PARTIAL | COMPLETE | PARTIAL |
| DXA-02 Positioning & Messaging | IMPLEMENTED | COMPLETE | COMPLETE | COMPLETE |
| DXA-03 README Redesign | IMPLEMENTED | COMPLETE | COMPLETE | COMPLETE |
| DXA-04 Visual Experience | IMPLEMENTED | PARTIAL | PLANNED | PARTIAL |
| DXA-05 Public Documentation Journey | PLANNED | PLANNED | PLANNED | PLANNED |
| DXA-06 Evaluation Accessibility | PLANNED | PLANNED | PLANNED | PLANNED |
| DXA-07 Quick Start Qualification | PLANNED | PLANNED | PLANNED | PLANNED |
| DXA-08 Lightweight Quick Start | PLANNED | PLANNED | PLANNED | PLANNED |
| DXA-09 Flagship WOW Scenario | PLANNED | PLANNED | PLANNED | PLANNED |
| DXA-10 Interactive Playground | PLANNED | PLANNED | PLANNED | PLANNED |
| DXA-11 Video & Animated Demo | PLANNED | PLANNED | PLANNED | PLANNED |
| DXA-12 Discoverability & Community | PLANNED | PLANNED | PLANNED | PLANNED |
| DXA-13 Adoption Validation & Metrics | PLANNED | PLANNED | PLANNED | PLANNED |

## 8. Program boundaries

- Do not replace or redefine existing technical roadmaps.
- Do not modify core platform architecture merely to improve marketing presentation.
- Do not create a new agent orchestration mechanism.
- Do not change licensing rights without explicit authorization.
- No fabricated demonstrations, misleading claims, invented user feedback or artificial adoption metrics.
- Do not equate stars with product-market fit.
- Preserve canonical technical documents and evidence.

## 9. Satellites

- [DXA-01 First Impression Audit](satellites/DEVELOPER_EXPERIENCE_AND_ADOPTION_FIRST_IMPRESSION_AUDIT.md)
- [DXA-02 Positioning & Messaging](satellites/DEVELOPER_EXPERIENCE_AND_ADOPTION_POSITIONING.md)

## 10. Status notes

- DXA-01: deliverables are on `development` (PR #950, a383831f3); CI on the PR head passed (no failed check). Verification
  stays PARTIAL because the review was a peer review by a subagent of the implementer session, not a separate session,
  and the parent session was not Sonnet. T-IGX-155-A is closed by T-IGX-163-A; independence is not claimed. See DXA-02
  section 1 for the settlement.
- DXA-02: deliverables are on `development` (PR #957, 4c497f5c5); CI on the PR head passed (no failed check). The
  review `Review: PASS @ 308ed73ba` was by separate session local_1630135e. T-IGX-158-A is closed by T-IGX-163-A.
- DXA-03: the redesigned root README and the directly related onboarding and licence-consistency corrections are on
  `development` (PR #961, merge 664380ea6; Operator merge). The review `Review: PASS @ 3341b39aa` was by a separate
  session; the later PR head 942098b44 only merged `development` in. The primary Quick Start starts at README source
  line 12 (first command at line 17). Claim refinement recorded in the plan of T-IGX-159-A: LLM suppression under
  unsatisfied evidence is stated as demonstrated within the bounded Governed Evidence Decision Proof only, not as a
  guarantee for every execution path. Open non-blocking nit: the T-IGX-159-A relocation map points "North Star:
  Autonomous Organization" at `AUTONOMOUS_WORK.md` instead of `docs/project/overview/AUTONOMOUS_ORGANIZATION.md`.
- DXA-04: PR for T-IGX-175-A (branch `igx/t-igx-175-a-dxa-04`, base 18395fe36): logo banner, readable Quick Start (heading
  at README line 17, first command at line 29) with the expected markers labelled as documented historical execution
  evidence, one conceptual operating-layer visual (SVG light/dark, marked conceptual), clearer lower sections, and the
  scenario overview PNGs re-encoded in place (about 1.41/1.53 MB to 0.53/0.58 MB). Verification is PARTIAL: local render
  checks only until the PR is rendered on GitHub and reviewed by a separate session; Publication stays PLANNED until the
  Operator merge. No new Quick Start run and no new OS qualification are claimed.
