# DXA-02 - Positioning and Messaging

Task DXA-02 of the [Developer Experience and Adoption roadmap](../DEVELOPER_EXPERIENCE_AND_ADOPTION_ROADMAP.md).
Canonical positioning for DXA-03 (README) and DXA-12 (discoverability). Inputs: the
[DXA-01 audit](DEVELOPER_EXPERIENCE_AND_ADOPTION_FIRST_IMPRESSION_AUDIT.md) section 12.1,
[WHY_INTERGRAX](../../../overview/WHY_INTERGRAX.md), [PROOFS](../../../proofs/PROOFS.md), [LICENSE](../../../../../LICENSE).
Wording here is the approved source text. It is not yet published to the README (DXA-03 decides final placement).
Evidence status vocabulary is PROOFS.md's: IMPLEMENTED, BOUNDED PROOF, PARTIAL, PLANNED, NOT CLAIMABLE.

## 1. DXA-01 residual settlement (verified 2026-12-06)

| Residual | Actual evidence | Settlement |
|----------|-----------------|------------|
| Parent session used Opus, not Sonnet | Per the DXA-02 mandate record (not verifiable in the repository), the DXA-01 orchestrator was an Opus session (`local_f4e3a278-e6be-4af3-ba23-64c4efd811a6`); its subagents were Sonnet | Formal residual stays. No history is rewritten. DXA-02 runs under a Sonnet orchestrator (ticket T-IGX-158-A) |
| Reviewer was a subagent of the implementer session | T-IGX-155-A records "not a separate session, so not eligible for agent merge" | Formal residual stays. The review is a peer review, not a separate-session review. Substantive content is not re-reviewed here; DXA-02 does not rely on it beyond the facts cited |
| T-IGX-155-A lifecycle is `plan_approved` | On `development` it was never advanced; PR #950 was merged by the Operator by hand (merge commit a383831f3) | Open, administrative. Closing it needs its own PR and authority; this ticket does not edit another ticket's approval, session, review or lifecycle fields. Proposed: a separate closeout PR in the style of #948 |
| Roadmap records DXA-01 IN_PROGRESS | Both deliverables are on `development`; the Architect confirmed blob identity; independent review was a peer review | Register updated to the evidence: implementation and publication `COMPLETE`, verification `PARTIAL`, overall `PARTIAL` (see the roadmap) |
| governance-fast on the PR head incomplete at audit time | PR #950 head 7e821ca82: ticket-governance, boundary-gates, enterprise-debt-register, arch-freeze-manifest-drift, held-path-freeze, ENT-AUDIT-X and Regression gate (job `governance-fast` included) all `completed success`. Push runs on a383831f3: boundary-gates, enterprise-debt-register, arch-freeze-manifest-drift, held-path-freeze and Regression gate (`governance-fast` success) succeeded | Closed on evidence. A `ticket-governance` failure on a383831f3 belongs to a `pull_request` run with base `main` (history gate over old commits), not to PR #950 |

## 2. Primary positioning (AC-02)

| Element | Text |
|---------|------|
| Category | **The Operating Layer for Governed AI** |
| Tagline | **Intergrax - the operating layer for governed AI.** |
| Value proposition (11 words) | Build AI applications with enforceable policies, controlled actions, and verifiable decisions. |
| Strategic message | "AI can make mistakes. Your execution boundary should not." A design goal for configured boundaries, never a reliability guarantee. Use it as a pull-quote after the value proposition, never as a headline claim |
| Introduction (48 words) | Intergrax is a reusable operating layer for specialized AI applications. Your product defines what is allowed; Intergrax enforces it at execution boundaries: policy checks, controlled actions, durable runs with recovery, and persisted evidence you can review afterwards. The source is public for inspection; running it requires written permission. |

**Engineering problem.** A demo model call is easy. A product whose answer or action must be allowed by policy, backed by
evidence, authorized at execution time and recoverable after failure is not. Teams rebuild knowledge access, policy,
approvals, tool control, recovery and audit trails around every AI workflow, and each rebuild means something slightly
different. **Why Intergrax exists:** to hold those boundaries once, so the product keeps only its domain meaning.
**Product owns meaning; platform owns enforcement.**

## 3. Audience hierarchy (AC-03)

One entry path per reader; no separate landing pages. The README keeps one primary route and links the others.

| Tier | Reader | Practical problem | Intergrax value | Next action |
|------|--------|-------------------|-----------------|-------------|
| Primary | AI engineers and application builders | The model's answer or tool call is not controlled; every workflow re-implements guards | A governed boundary around knowledge, tools and recovery, with evidence per run | Read the Quick Start; request evaluation permission if you want to run it |
| Secondary | Software and AI architects | Unclear who owns policy and authority between agent, product and platform | An explicit responsibility split with documented boundaries | Read [WHY_INTERGRAX](../../../overview/WHY_INTERGRAX.md) |
| Secondary | Engineering leaders and CTOs | Cost of repeating governance work per AI product; audit exposure | A reusable layer; the saving is a hypothesis, not a result | Read the claims register (section 7), then [PROOFS](../../../proofs/PROOFS.md) |
| Secondary | Technical evaluators | Cannot tell implemented from planned | Status labels and bounded proofs with limitations | Open PROOFS; request permission to reproduce a proof |
| Secondary | Design partners | Need one concrete workflow validated | A reference product (LKW) and a defined evaluation route | Contact route in LICENSE section 9; see [PARTNERS](../../../community/PARTNERS.md) |

## 4. Differentiators (AC-04)

Intergrax does not claim a longer feature list. Agent frameworks shape agent behavior; Intergrax owns the application
operating boundary around it. Other stacks provide governance, persistence, observability or guardrails, and similar
patterns can be built on them; no uniqueness is claimed. Four differentiators, each tied to evidence in section 7:

| # | Differentiator | Blurb | Evidence (status) |
|---|----------------|-------|-------------------|
| 1 | Governed execution | Policy, denial and human approval attach to named execution steps instead of scattered conditionals | WHY spine 2; Governed Evidence Decision Proof (BOUNDED PROOF) |
| 2 | Evidence-based decisions | An answer proceeds only when the required evidence is admissible; when it is not, the model is not asked | Governed Evidence Decision Proof: temporal admissibility, LLM suppression (BOUNDED PROOF) |
| 3 | Controlled actions and authority | Consequential tool calls cross a platform boundary where authority is checked at execution time and recorded | Governed proof (execution-time authority, BOUNDED PROOF); wider wiring is PARTIAL |
| 4 | Durable execution and recovery | A run keeps its identity and result across a restart; failure handling is classified and bounded | Trusted Ask durability proof (BOUNDED PROOF) |

"Reusable application foundations" is not a differentiator yet: cross-product acceleration is unproven (NOT CLAIMABLE).

**Agent behavior versus operating boundary.** An agent decides what to try. The operating boundary decides what may
proceed: which evidence is admissible, which action is authorized, what is persisted, how a failed run recovers.

## 5. Examples from accepted evidence (AC-05)

| Example | User problem | Demonstrated behavior | Value | Limitation |
|---------|--------------|----------------------|-------|------------|
| 1. Cited answer from indexed knowledge (LKW Product Quick Start) | Is an answer grounded in my documents, and can I check it later? | Managed sample upload, indexing, grounded Ask returning `AURORA-17` with source `lkw_product_quickstart.txt`, and persisted Ask-run verification | A reviewable answer with its source and a saved execution record | One documented local run; indexed knowledge only; script-driven, no end-user UI; Docker and `uv` required; the 15-minute target is not validated |
| 2. Evidence admissibility and LLM suppression (Governed Evidence Decision Proof) | What stops the model from answering when required live evidence is missing or stale? | Four policy-derived obligations, four controlled live providers over real HTTP, execution-time authority, temporal admissibility, typed failures; the LLM is suppressed when admissibility is unsatisfied | The decision to answer is made by policy and evidence, not by the model | LIVE_ONLY over controlled providers; not external SaaS validation; not the Quick Start; not a canonical manifest entry (LKW-PROOF-05) |
| 3. Durable indexed Ask (Trusted Ask) | Does the system lose an answer when the runtime restarts? | Completed first Ask with evidence, non-destructive restart, completed second Ask without resync or reindex, first Ask run unchanged | Execution evidence survives restart | Local Ollama and Qdrant runtime; indexed knowledge only; no production, provider-wide or commercial claim |

Not used as examples: Scenario Factory and its Scenario Proofs (PLANNED, not implemented); mixed indexed plus
authorized-live Hybrid Ask (incomplete).

## 6. Evaluation accessibility (AC-09)

[LICENSE](../../../../../LICENSE) is authoritative. Section 2 grants no general licence to run, modify, build on,
commercially use, host or redistribute the materials. Section 3: viewing, forking or cloning on GitHub is not
permission to run. Section 9: written permission may be requested for evaluation; a request is not permission.

| Level | What the reader may do | Condition |
|-------|------------------------|-----------|
| Inspect | Read the source, documents, proofs and claims | Public access |
| Request | Ask the Licensor for written permission to evaluate | Contact route in LICENSE section 9 |
| Run | Execute the Quick Start or a proof | Only with written permission |

DXA-02 changes no right and drafts no alternative licence; DXA-06 owns that. **Downstream correction items:**
(1) PROOFS.md header calls Intergrax "source-available under the Intergrax Evaluation and Collaboration License 1.0",
which LICENSE does not state; (2) README line 244 and the LKW Quick Start invite running without the permission
notice (DXA-F02); (3) the PROOFS.md note "source-available" should match LICENSE wording; (4) other historical headers
are not inventoried here and go to DXA-06.

## 7. Claims register (AC-06)

| Statement | Canonical evidence | Status | Limitations | Approved README wording |
|-----------|--------------------|--------|-------------|-------------------------|
| Local indexed Ask returns a cited answer with persisted run verification | PROOFS LKW table; [Quick Start](../../../../../applications/local_workspace_application/docs/product/QUICKSTART.md) | BOUNDED PROOF | Indexed only; script-driven; one documented run; permission required | "A documented local run answers from indexed knowledge, cites its source and verifies the saved run." |
| Evidence admissibility is enforced; the LLM is suppressed when unsatisfied | [Governed proof](../../../../../applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md) | BOUNDED PROOF | Controlled live providers; no external SaaS | "A bounded proof shows an unsatisfied evidence requirement stops the model from answering." |
| A completed Ask survives a restart | PROOFS Trusted Ask row | BOUNDED PROOF | Local runtime; indexed only | "A bounded proof keeps a completed Ask unchanged across a restart." |
| Policy and authority are enforced at configured execution boundaries | WHY spine 1-3; governed proof | PARTIAL | Wired paths only; not every path is wired | "Policy and authority are enforced at the boundaries a product configures." |
| Runs carry identity and structured evidence | WHY spine 4, 6 | PARTIAL | Where mechanisms are connected | "Governed runs can produce reviewable evidence." |
| Platform responsibilities are reusable across products | WHY; README | PLANNED | One reference product; acceleration unproven | "The design intent is reuse across products; this is not yet measured." |
| Token optimization mechanisms exist | PROOFS Token table | IMPLEMENTED | Not globally enabled; no savings claim | Do not feature in the headline |
| Faster build of each next product; universal savings | WHY; PROOFS | NOT CLAIMABLE | No measurement | Do not state |
| Production readiness; commercial or real-user validation; external SaaS; universal OS support; finished autonomous workforce | PROOFS non-claims | NOT CLAIMABLE | No accepted evidence | Do not state |
| Mixed indexed plus authorized-live Hybrid Ask | PROOFS | NOT CLAIMABLE | Incomplete | Do not state |
| Scenario Proofs, Scenario Factory | PROOFS | PLANNED | Not implemented | Mention only as planned |

## 8. Messaging package (AC-07)

**README headline:** Intergrax - the operating layer for governed AI.
**Subtitle:** Build AI applications with enforceable policies, controlled actions, and verifiable decisions.
**Opening paragraph:** the introduction in section 2.
**GitHub repository description (under 350 characters):** "Operating layer for governed AI applications: policy enforcement, controlled actions, durable execution and reviewable evidence. Proprietary, source visible for inspection; running requires written permission."

**Differentiator blurbs.** *Governed execution:* policy, denial and approval sit at named execution steps. *Evidence-based
decisions:* no admissible evidence, no model answer. *Controlled actions:* tool calls cross an authority check and are
recorded. *Durable execution:* runs keep identity and results across a restart.

**Why Intergrax?** Agent frameworks shape agent behavior. Your product still needs rules for what may proceed, proof of
why it did, and recovery when it fails. Intergrax holds those boundaries once, so each AI product keeps only its domain.

**Who is it for?** AI engineers and application builders first; architects, engineering leaders, technical evaluators and
design partners second.

**Current status.** Active R&D. Local Knowledge Workspace is the reference product at Backend Product Alpha / MVP with
bounded proofs. No production readiness, real-user validation or commercial validation is claimed.

**CTAs.** Primary: *Read the Quick Start* (the LKW Quick Start is the primary onboarding route because it has a
recorded expected output; DXA-07 qualifies it). Secondary: *See the evidence* (PROOFS), *Request evaluation permission*
(LICENSE section 9), *Build with Intergrax* ([Builder Quick Start](../../../builders/BUILDER_QUICKSTART.md)).

**Licence and evaluation notice.** Proprietary software, all rights reserved. Viewing, forking or cloning grants no right
to run or modify it. Written permission from the Licensor is required; see LICENSE.

**Illustrative README opening** (20 lines; the Quick Start heading is at line 11; existing commands and recorded output
only; not published here):

```markdown
# Intergrax - the operating layer for governed AI

Build AI applications with enforceable policies, controlled actions, and verifiable decisions.

Intergrax is a reusable operating layer for specialized AI applications. Your product defines what is allowed;
Intergrax enforces it at execution boundaries and keeps persisted evidence you can review afterwards.

> **Proprietary software. All rights reserved.** Viewing, forking or cloning this repository does not grant permission
> to run or modify it. Running the Quick Start needs written permission; see [LICENSE](LICENSE).

## Quick Start (requires written permission)

Needs Docker with Compose, `uv`, 20 GiB free disk. From the repository root run the command for your system
(Windows `applications\local_workspace_application\scripts\run-lkw-product-quickstart-windows.bat`; Linux and macOS use
the matching `.sh`, see the [Quick Start](applications/local_workspace_application/docs/product/QUICKSTART.md)).
Expected result of the documented run: `lkw_quickstart_result=PASS`, `answer_marker=AURORA-17`,
`citation_file=lkw_product_quickstart.txt`, `persisted_run_verified=true`.

[Evidence](docs/project/proofs/PROOFS.md) · [Why Intergrax](docs/project/overview/WHY_INTERGRAX.md) ·
[Builder Quick Start](docs/project/builders/BUILDER_QUICKSTART.md) · [Request permission](LICENSE)
```

## 9. Acceptance and open items

AC-01 section 1. AC-02 section 2. AC-03 section 3. AC-04 section 4. AC-05 section 5. AC-06 section 7. AC-07 and AC-08
section 8. AC-09 section 6. AC-10 to AC-12 are process records in ticket T-IGX-158-A. Open for later tasks: README
placement (DXA-03), notice consistency (DXA-06), Quick Start qualification and Linux/macOS evidence (DXA-07),
repository description publication (DXA-12). No benchmark was repeated and no product code changed.
