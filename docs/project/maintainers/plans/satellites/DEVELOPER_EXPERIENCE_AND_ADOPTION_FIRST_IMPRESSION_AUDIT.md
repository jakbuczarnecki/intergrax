# DXA-01 - First Impression Audit

| Field | Value |
|-------|-------|
| Task | DXA-01 First Impression Audit (W0, P0) |
| Audit date | 2026-12-06 |
| Baseline | `development` @ `477493bd4a32896a958f97bea766132e58dddbd6` (tree `6d1e8f1f06fa55b62bc4d11c5ad3d5ad78eae21a`) |
| Roadmap | [Developer Experience & Adoption - Master Roadmap](../DEVELOPER_EXPERIENCE_AND_ADOPTION_ROADMAP.md) |

**Heuristic expert assessment, not a user study or certification.**

## 1. Executive conclusion

A first-time visitor to the public repository cannot find a way to run Intergrax near the top of the README. The
README has no runnable command at all; the only commands live one click away in the LKW Quick Start. The value
proposition is stated abstractly, the proprietary notice appears three times, and the page is long (478 lines,
13 second-level sections plus 6 third-level). The Quick Start heading renders about 8,800 px (desktop) and about 9,500 px (mobile)
down the page.

Key barriers, in order of severity:

1. No Quick Start or command near the top of the README (DXA-F01).
2. The README invites running the product while the LICENSE grants no general right to run; the LKW Quick Start
   carries no permission notice (DXA-F02).
3. Abstract value proposition and stacked notices before any reader path (DXA-F03).
4. Stale `main` references and unverified platform claims (DXA-F04, DXA-F05).
5. Heavy prerequisites with unmeasured time, and no visible output of a run (DXA-F06, DXA-F07).

The heuristic rubric (section 7) places the Intergrax README below the benchmarked public repositories on onboarding
criteria. This audit makes no causal claim between README quality and popularity or star counts. The external
feedback that triggered the program is an anecdotal signal (section 5).

## 2. Verified baseline

| Fact | Value | Source / locator |
|------|-------|------------------|
| Baseline commit | `477493bd4a32896a958f97bea766132e58dddbd6`, tree `6d1e8f1f06fa55b62bc4d11c5ad3d5ad78eae21a` | `git fetch` of `origin/development`, 2026-12-06 08:06Z; identical to the previously observed baseline `477493bd4` |
| Default branch | `development` | GitHub repository API, 2026-12-06 08:08Z |
| Visibility | public | GitHub repository API |
| Stars / forks | 6 / 0 | GitHub repository API |
| Licence metadata | `NOASSERTION` (custom proprietary [LICENSE](../../../../../LICENSE), 46 lines) | GitHub repository API; `LICENSE` |
| Description | "Proprietary, all-rights-reserved operating layer for governed AI applications - policy, authority, evidence, execution, and recovery. No general license is granted; see LICENSE." | GitHub repository API |
| Homepage | `https://github.com/jakbuczarnecki/intergrax/blob/main/docs/project/overview/WHY_INTERGRAX.md` (points at branch `main`) | GitHub repository API |
| Topics | 20: agent-orchestration, agent-os, agentic-ai, agents, ai-agents, ai-governance, ai-platform, ai-safety, audit-trail, durable-execution, generative-ai, harness-ai, human-in-the-loop, llm, llmops, mcp, multi-agent-systems, observability, policy-engine, rag | GitHub repository API |
| Releases / tags | 0 / 0 | GitHub repository API |
| Social preview | custom image set (`usesCustomOpenGraphImage=true`) | GitHub repository API |
| Discussions / issues | discussions disabled, issues enabled | GitHub repository API |
| Community profile | 100% (code of conduct, CONTRIBUTING, PR template, licence, README); no issue template | GitHub community profile API |
| `main` branch | exists at `a11ef73e9` (2026-11-23); 1868 commits behind `development`, 0 ahead | GitHub compare API |

The `main` staleness matters because the repository homepage and the Builder Quick Start direct visitors to `main`
(DXA-F04).

## 3. Onboarding inventory

All locators refer to the baseline commit.

### 3.1 README ([README.md](../../../../../README.md), 478 lines by `wc -l`)

| Item | Locator | Observation |
|------|---------|-------------|
| Outline | L1 H1. The 13 H2 sections start at L40 Choose your path, L60 Why this matters, L91 Explore Intergrax, L109 Real problems, L176 LKW, L242 Try LKW, L270 Explore the Platform, L321, L347, L372, L398, L416 and L466 License and collaboration. Third-level headings include L138, L160, L182, L250, L428 and L444; the Quick Start entries L205 "A. Product Quick Start" and L216 "B. Governed Evidence Decision Proof" are H4 | 13 H2 and 6 H3 sections (`grep -c '^## '` and `'^### '` at the baseline) |
| Value proposition | L1-9 | Abstract |
| Badges | L11-13 | |
| Proprietary notice | L15-17 (blockquote), L33, L468-470 | Appears three times |
| Navigation links | L19 | Three links |
| Positioning | L21-23 | Blockquote before any reader path |
| Hero image | L25-31 | Light/dark picture |
| Current reality | L35 | |
| Choose your path | L40-56 | Table of 7 audiences; Builder row links the Builder Quick Start (L44) |
| Quick Start link | L214, L246 | Links to the LKW Quick Start; no command in the README |
| Run invitation | L244 | "Run the supported Product Quick Start on Windows, Linux, or macOS." |
| Runnable commands | none | No clone, `uv`, `docker` or script command anywhere in the README |

### 3.2 LKW Quick Start ([QUICKSTART.md](../../../../../applications/local_workspace_application/docs/product/QUICKSTART.md), 250 lines)

| Item | Locator | Observation |
|------|---------|-------------|
| Licence / permission notice | none | No LICENSE or permission notice (grep) |
| Prerequisites | L9-15 | Repository clone, Git, Docker with Compose, `uv` on PATH, at least 20 GiB free (safety floor) |
| Duration | L17 | First-run duration depends on image downloads, model download, network speed and machine performance; the 15-minute target is "not yet externally validated" |
| Commands | L23-27 | Per OS (`.bat` / `.sh`) |
| Success marker | text | `AURORA-17` |
| Verified run | L35-49 | "One verified local run on a developer machine"; operating system not stated in that section |
| Platform limit | L166 | No Linux or macOS live certification unless the reader runs it |
| Downloads | L174-176 | Docker images may be downloaded on first run; when the generation or embedding provider is Ollama, the configured model may also be downloaded (see also L17) |
| Shutdown | L212 | Stop the stack |
| Interface | L236 | Script-driven, no UI |

### 3.3 Builder Quick Start ([BUILDER_QUICKSTART.md](../../../../../docs/project/builders/BUILDER_QUICKSTART.md), 190 lines)

| Item | Locator | Observation |
|------|---------|-------------|
| Proprietary notice | L3-9 | States separate written permission is required to install, run and modify (consistent with the LICENSE) |
| `main` branch requirement | L50, L59 | Requires a clone "on the `main` branch"; `main` is 1868 commits behind `development` |
| Steps | body | `uv sync`, scaffold, `uv sync --extra llm-ollama`, pytest, uvicorn on port 8091 |
| LLM | L53 | Stub LLM; no Ollama server needed |

### 3.4 Licence notices and platform claims

- [LICENSE](../../../../../LICENSE) section 2: no general licence to run protected materials; section 3: viewing,
  forking or cloning is not permission to run; section 9: contact for written permission.
- README L244 names Windows, Linux and macOS, while the LKW Quick Start L166 limits certification and L35-49 records
  one verified run on an unstated operating system.

### 3.5 Documentation map and link integrity

Supporting pages: [PUBLIC_DOCUMENTATION_MAP.md](../../../community/PUBLIC_DOCUMENTATION_MAP.md) (290 lines; L25 "Three
ways to evaluate", L36 "Start by what you want to do"), [PROOF_LIBRARY.md](../../../proofs/PROOF_LIBRARY.md) (279
lines), [PROOFS.md](../../../proofs/PROOFS.md) (273 lines; L198 "What Intergrax does not currently claim"),
[WHY_INTERGRAX.md](../../../overview/WHY_INTERGRAX.md) (265 lines).

A script check of relative links found 0 broken targets among README (171 links), LKW Quick Start (12), Builder Quick
Start (16), PUBLIC_DOCUMENTATION_MAP (109), PROOF_LIBRARY (40), PROOFS (33) and WHY_INTERGRAX (25). The check tests
file existence only; anchors were not checked.

## 4. Rendered versus source observations

One-time browser measurements of github.com rendering of `https://github.com/jakbuczarnecki/intergrax` on 2026-12-06
(about 08:12Z), built-in browser. They are point-in-time and not a user-behaviour measurement.

| Metric | Desktop 1024x768 | Mobile 375x812 |
|--------|------------------|----------------|
| README article starts at (px) | 2469 | 1592 |
| "Choose your path" heading (px) | 3718 | 3452 |
| "A. Product Quick Start" heading (px) | 8819 | 9528 |
| "Try LKW" heading (px) | 9816 | 10764 |
| "License and collaboration" heading (px) | not recorded | 23497 |
| Total README height (px) | 17998 | not recorded |

The Quick Start heading sits about 11.5 viewport heights from the top of the page on desktop (about 8.3 below the
README start) and about 11.7 viewport heights on mobile.

Not observed: dark-mode rendering, image byte sizes, real user behaviour.

## 5. Adoption baseline

GitHub repository API, 2026-12-06 08:08Z, using the repository owner's existing access.

| Metric | Value |
|--------|-------|
| Stars | 6 |
| Forks | 0 |
| Traffic window | 2026-11-22 to 2026-12-05 (14 days) |
| Views | 900 total / 36 unique |
| Clones | 13,318 total / 1,335 unique |
| Referrers | github.com only (3 views / 2 unique) |
| Top paths | dominated by `/pulls`, `/graphs/traffic` and single PR pages |

Limits, stated explicitly:

- Figures are aggregate only. No visitor, session or individual funnel can be derived from them.
- The paths and referrers indicate owner and agent activity. Clone counts very likely include automation (CI, agent
  worktrees, Actions) and are not attributable to external adoption.
- No attribution is made between README state and any metric. Correlation is not attribution.
- External feedback (an operator-supplied email quote: no quick start near the top; 6 stars) is an anecdotal signal.
  No sender identity is recorded and it is not verified user research.
- Stars are not product-market fit.

Raw traffic JSON is kept as a session artifact outside the repository.

## 6. Benchmark

Seven public repositories. README source was read through the GitHub API on 2026-12-06 08:08Z (source evidence, not
rendered pages; time claims were not tested). Each repository is pinned to an immutable commit and README blob.

| Repository | Commit SHA (12; full SHA in section 14) | README blob (12) | README lines | Licence | Stars / forks | Observed |
|------------|-----------------|------------------|--------------|---------|---------------|----------|
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain/tree/92755211c7b9) | `92755211c7b9` | `aeea8c38765f` | 80 | MIT | 150,440 / 25,241 | 2026-12-06 |
| [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph/tree/1947e3b58703) | `1947e3b58703` | `97c31e9cb4d8` | 82 | MIT | 45,899 / 7,956 | 2026-12-06 |
| [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI/tree/4a8b2e56c9d8) | `4a8b2e56c9d8` | `7c049f36e74f` | 739 | MIT | 61,556 / 9,400 | 2026-12-06 |
| [microsoft/autogen](https://github.com/microsoft/autogen/tree/8390985108cb) (archived) | `8390985108cb` | `042b9df197a2` | 247 | CC-BY-4.0 docs / MIT code (L228-231) | 61,968 / 9,446 | 2026-12-06 |
| [microsoft/agent-framework](https://github.com/microsoft/agent-framework/tree/567e4d458b59) | `567e4d458b59` | `937539b95ce8` | 239 | MIT | see note | 2026-12-06 |
| [agno-agi/agno](https://github.com/agno-agi/agno/tree/1999ff790dae) | `1999ff790dae` | `5d0d4b7a149d` | 98 | Apache-2.0 | 43,404 / 6,390 | 2026-12-06 |
| [temporalio/temporal](https://github.com/temporalio/temporal/tree/c973d3f23eac) | `c973d3f23eac` | `d89e30ebb986` | 80 | MIT | 24,900 / 2,195 | 2026-12-06 |

Notes:

- microsoft/autogen is archived (repository metadata `archived=true`; README L18-31 is a caution that redirects to
  Microsoft Agent Framework). It is recorded and scored for reference only, and microsoft/agent-framework is the
  active project used for comparison.
- The star figure returned by the API for microsoft/agent-framework (177 stars, 883 forks as observed) looks anomalous
  and is not interpreted; it is not used in any conclusion.
- Star counts are context only and are not used in scoring.
- Competitor marketing language is not reproduced. Only structural patterns are described.

Structural patterns per repository (README source):

| Repository | Headline | Quick Start placement | Path and barriers | Demo material | Call to action | Applicable pattern | Unsuitable for Intergrax |
|------------|----------|-----------------------|-------------------|---------------|----------------|--------------------|--------------------------|
| langchain | short category line, L12 | `## Quickstart` L29; `uv add langchain` L32; runnable 2-line block L35-40 | provider API key implied by the model string at L38, not stated | logo only | install, then docs | Quick Start within the first ~30 lines; beginner redirect L26-27 | download badges, platform upsell |
| langgraph | one-sentence description of the library's layer and purpose, L12; list of adopters L24 | `pip install` L27; no runnable code; Quick Start is a link at L65 | install only | logo only | link-out | durable execution and human-in-the-loop feature framing L39-43 | no code path |
| crewAI | headline L56 | `### Getting Started` L152; install L199-227; run `crewai create/install/run` L262, L378-379 | Python 3.10-3.13, `uv`, provider key, optional search key (L370-373) | videos L156, L415-433; banner L139 | L23, L554 | table of contents, "when to use", telemetry disclosure L588-617, FAQ | 739-line README; commercial control-plane section L67-81 before Quick Start; stale sample output L245 |
| autogen (archived) | L16 against caution L18-31 | Installation L33; Quickstart L49; Hello World L57-69 | OpenAI key L51 | screenshots L180, L194 | L202-208 | honest status notice with migration route at the top | working Quick Start beneath an archive warning |
| agent-framework | L12-14; fit check L31-38 | `pip install` L84; Quickstart L108; runnable L114-142 | Azure CLI login L116; Foundry project and endpoint L125-132 | intro video L19-29 | L203-207 | fit-check section, troubleshooting table, design-document links L229-230 | cloud-account-bound Quick Start |
| agno | three-part capability framing, L12, L17-21 | `## Get started` L31 is a prompt for a coding agent (L35-39); no manual install | Postgres L43 | logo only | L84-88 | capability-to-docs table L60-72; telemetry opt-out L96 | no manual Quick Start; hosted UI dependence |
| temporal | short statement of what the platform is, L23-24 | Getting Started L33-40; `brew install temporal` L38; `temporal server start-dev` L39 | local dev server | video thumbnail L29; Web UI at `localhost:8233` L60 | L76 | two-command local start; explicit "what this repository contains" L64; short README | heavy badges |

## 7. Rubric

Weighted heuristic rubric, eight criteria, weights sum to 100.

| ID | Criterion | Weight | Meaning at a high score |
|----|-----------|--------|-------------------------|
| C1 | Value proposition clarity | 15 | What the project is, for whom, and why, stated plainly in the first screen |
| C2 | Quick Start discoverability | 20 | A runnable first step is reachable in the first screen or two |
| C3 | Onboarding friction | 15 | Few prerequisites, few accounts or keys, small downloads, clear steps |
| C4 | Demonstration value | 15 | The reader can see or experience real behaviour without a full setup |
| C5 | Visual and information hierarchy | 10 | Scannable structure, proportionate length, no repetition |
| C6 | Navigation | 10 | Clear routes by reader intent to deeper material |
| C7 | Evaluation accessibility | 10 | The reader may legally and practically try it |
| C8 | Community and next action | 5 | Clear route to feedback, contribution or contact |

Anchored scale (generic):

| Score | Anchor |
|-------|--------|
| 0 | Absent or contradicted by the evidence |
| 1 | Present only in a form that most readers would miss or be unable to use |
| 2 | Present but with significant defects that block or confuse a typical reader |
| 3 | Adequate; typical readers succeed with some effort or minor defects |
| 4 | Good; clear with minor gaps |
| 5 | Exemplary for this criterion |

Per-criterion reading of the anchors: C2 anchors on distance to the first runnable command; C3 on the number of
prerequisites, keys and downloads; C4 on whether demo material shows real behaviour; C7 on whether the licence and the
text permit a reader to try the product.

Scoring method: contribution = score / 5 x weight. A criterion without sufficient evidence is recorded as
NOT_VERIFIED; its contribution is excluded, and the normalized score is the sum of contributions divided by the sum of
the weights of observed criteria, times 100. No criterion was NOT_VERIFIED in this run. All arithmetic below was
produced by a script, not by hand.

Limitation specific to the benchmark: C4 and C5 for benchmark repositories are judged from README source only;
rendered pages were not opened.

### 7.1 Scores

| Repository | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 |
|---|---|---|---|---|---|---|---|---|
| Intergrax | 2 | 1 | 2 | 2 | 2 | 3 | 1 | 2 |
| langchain-ai/langchain | 4 | 5 | 4 | 1 | 4 | 4 | 5 | 4 |
| langchain-ai/langgraph | 4 | 2 | 3 | 1 | 4 | 4 | 5 | 3 |
| crewAIInc/crewAI | 4 | 3 | 2 | 4 | 3 | 4 | 4 | 4 |
| microsoft/autogen (archived, reference only) | 2 | 4 | 3 | 3 | 3 | 4 | 3 | 3 |
| microsoft/agent-framework | 4 | 4 | 2 | 4 | 4 | 5 | 4 | 4 |
| agno-agi/agno | 3 | 2 | 2 | 1 | 3 | 4 | 4 | 2 |
| temporalio/temporal | 4 | 4 | 4 | 3 | 4 | 3 | 5 | 4 |

### 7.2 Contributions and normalized scores (script output)

| Repository | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | Total contribution | Observed weight | Normalized score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Intergrax | 6.0 | 4.0 | 6.0 | 6.0 | 4.0 | 6.0 | 2.0 | 2.0 | 36.0 | 100 | 36.0 |
| langchain-ai/langchain | 12.0 | 20.0 | 12.0 | 3.0 | 8.0 | 8.0 | 10.0 | 4.0 | 77.0 | 100 | 77.0 |
| langchain-ai/langgraph | 12.0 | 8.0 | 9.0 | 3.0 | 8.0 | 8.0 | 10.0 | 3.0 | 61.0 | 100 | 61.0 |
| crewAIInc/crewAI | 12.0 | 12.0 | 6.0 | 12.0 | 6.0 | 8.0 | 8.0 | 4.0 | 68.0 | 100 | 68.0 |
| microsoft/autogen (archived, reference only) | 6.0 | 16.0 | 9.0 | 9.0 | 6.0 | 8.0 | 6.0 | 3.0 | 63.0 | 100 | 63.0 |
| microsoft/agent-framework | 12.0 | 16.0 | 6.0 | 12.0 | 8.0 | 10.0 | 8.0 | 4.0 | 76.0 | 100 | 76.0 |
| agno-agi/agno | 9.0 | 8.0 | 6.0 | 3.0 | 6.0 | 8.0 | 8.0 | 2.0 | 50.0 | 100 | 50.0 |
| temporalio/temporal | 12.0 | 16.0 | 12.0 | 9.0 | 8.0 | 6.0 | 10.0 | 4.0 | 77.0 | 100 | 77.0 |

### 7.3 Evidence locators

Benchmark scores (README source at the pinned commits):

| Repository | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 |
|---|---|---|---|---|---|---|---|---|
| langchain | L12, L24 | L29-40 | L32-40 | logo only | 4 H2 sections | L74-80 | MIT; `uv add` | L77-79 |
| langgraph | L12, L24 | L27; link L65 | install only | logo only | L35-76 | L61-76 | MIT | L68, L73-75 |
| crewAI | L56-62 | L199-227, L378 after L67-108 | L196-373 | L156, L415-433 | long page with table of contents | L13-24, L86-108 | MIT; cloud trial L19 | L23, L554 |
| autogen (archived) | L16 against L18-31 | L33-69 | L51, L76 | L180, L194 | L212-218 | L210-224 | L228-231, archived | L202-208 |
| agent-framework | L12-14, L31-38 | L84, L114 | L116, L125-132 | L19-29, L63 | L31-232 | L99-106, L184-201 | MIT; Azure account for the Quick Start | L203-207 |
| agno | L17-21 | L31-39 | L33-48 | logo only | L60-72 | L60-82 | Apache-2.0; hosted UI | L84-88 |
| temporal | L23-24 | L33-40 | L38-39 | L29, L60 | L13-17 | L16-17, L72-76 | MIT; local dev server | L76 |

Intergrax scores (baseline commit):

| Criterion | Score | Evidence |
|-----------|-------|----------|
| C1 | 2 | README L1-9 abstract; three blockquotes L15-23 before any path |
| C2 | 1 | No command in the README; Quick Start heading L205; rendered at 8819 px desktop, 9528 px mobile (section 4) |
| C3 | 2 | LKW Quick Start L9-17: Git, Docker with Compose, `uv`, at least 20 GiB, Docker image downloads and, with Ollama providers, model downloads (L17, L174-176); duration unmeasured |
| C4 | 2 | Hero diagram L25-31 and evidence-gate diagram; expected output `AURORA-17` exists only as text; no screenshot, animation or video of a run |
| C5 | 2 | 478 lines, 13 second-level sections (plus 6 third-level), notice repeated three times (L15-17, L33, L468-470) |
| C6 | 3 | Choose your path L40-56 and the documentation map, but 7 audiences and 171 links compete |
| C7 | 1 | LICENSE section 2: no right to run; README L244 invites running; LKW Quick Start has no notice |
| C8 | 2 | Collaboration and partner routes exist; discussions off, no issue template, no releases |

Scores are single-assessor heuristic judgements; they rank structural onboarding qualities and carry no statistical
meaning.

## 8. Findings register

Severity is the assessor's classification (Critical, High, Medium, Low). Journeys: Try, Build, Understand, Evidence,
Collaborate.

| ID | Severity | Journey | Evidence | Consequence | Correction | Owner | Acceptance condition | Dependencies |
|----|----------|---------|----------|-------------|------------|-------|----------------------|--------------|
| DXA-F01 | Critical | Try | README has no runnable command; Quick Start heading L205, rendered at 8819 px desktop / 9528 px mobile; commands only in LKW Quick Start L23-27 | A visitor must read most of the page to learn how to run the project | Place the primary Quick Start route in the first 30-40 source lines with validated rendering | DXA-03 | Rendered README shows the primary route in the first screens, validated on desktop and mobile | DXA-02 for final wording |
| DXA-F02 | Critical | Try | README L244 invites running; LICENSE sections 2, 3, 9; LKW Quick Start has no notice; Builder Quick Start L3-9 is correct | The README does carry the proprietary notice (L15-17, L33, L466-470); the defect is that README L244 and the LKW Quick Start invite running without a local permission statement, so documents are inconsistent | Add a consistent permission notice to README and LKW Quick Start now (DXA-03, DXA-05); decide evaluation options (DXA-06) | DXA-06, DXA-03 | Every onboarding document states the same permission position; any change of rights has a Project Owner decision and legal review | DXA-06 decision for any rights change |
| DXA-F03 | High | Understand | README L1-9 abstract; three blockquotes L15-23 before any path | Visitor cannot tell within seconds what the project does or what to do next | Define audiences, category and a concise value proposition, then apply it to the opening | DXA-02 | Approved positioning without unsupported superiority or production-readiness claims | DXA-01 |
| DXA-F04 | Medium | Build | Builder Quick Start L50, L59 require `main`; `main` is 1868 commits behind; repository homepage points at `main` | Builder users may clone a stale branch; broken first impression | Correct branch references in documentation; update the homepage (a GitHub setting) | DXA-05, DXA-12 | No obsolete branch reference in public onboarding documents; homepage resolves to current content | Authority for the GitHub setting change |
| DXA-F05 | High | Try | README L244 names Windows, Linux and macOS; LKW Quick Start L166 limits certification, L35-49 records one run on an unstated OS | Platform support is implied beyond what was tested | Qualify each platform separately; claim only what was tested | DXA-07 | Per-OS results recorded; documents claim only tested platforms | DXA-03 for wording |
| DXA-F06 | Medium | Try | LKW Quick Start L9-17 prerequisites; L17 duration "not yet externally validated"; L174-176 first-run image and Ollama model downloads | High effort before any value is seen; time unknown | Measure timing categories separately; design a lightweight path | DXA-07, DXA-08 | Measured results by timing category; lightweight path independently reproduced | DXA-06 for execution rights |
| DXA-F07 | Medium | Evidence | `AURORA-17` expected output is text only; no screenshot, animation or video of a run in README | The reader cannot see the product behave without running it | Add genuine output evidence and, later, recorded demonstrations | DXA-04, DXA-09, DXA-11 | Published material reflects actual behaviour and states its limitations | DXA-07, DXA-08 for genuine runs |
| DXA-F08 | Medium | Understand | 478 lines, 13 second-level sections (plus 6 third-level); notice at L15-17, L33, L468-470 | Density and repetition obscure the primary route | Condense and link to canonical documents; state the notice once clearly | DXA-03, DXA-04 | README length and structure reviewed against the information architecture in section 9 | DXA-02 |
| DXA-F09 | Low | Collaborate | 0 releases, 0 tags; discussions disabled; no issue template; referrers github.com only | Few signalled routes for feedback; no release presentation | Define feedback routes and release presentation with applicable authority | DXA-12 | Approved routes published; settings changes made by the party with authority | Authority for GitHub settings |
| DXA-F10 | Low | Evidence | Traffic section 5: 13,318 clones dominated by automation; 36 unique viewers | Aggregate traffic cannot support adoption conclusions | Build a privacy-respecting measurement baseline with explicit attribution limits | DXA-13 | Baseline with stated limits; observation windows reported | DXA-03 publication date |

## 9. README information architecture proposal

Proposed order of sections for the redesigned README (DXA-03 to decide final content):

1. Name, one-line purpose, and the proprietary-licence and permission notice (once, visible near the top).
2. What Intergrax is and who it is for (from DXA-02).
3. Primary onboarding route: one Quick Start with its prerequisites and the permission requirement.
4. What you will see (genuine output evidence).
5. Choose your path by intent: Try, Build, Understand, Explore Evidence, Collaborate.
6. Current capabilities and explicit non-claims (linked to the proof documents).
7. Documentation map and canonical architecture links.
8. Licence and collaboration (full terms linked).

### Illustrative opening

Illustrative, not published to README; final wording depends on DXA-02.

```markdown
# Intergrax

Intergrax is a governed AI operating layer: policy, authority, evidence, execution and recovery for AI applications.

> Proprietary software. All rights reserved. Viewing, forking or cloning this repository does not grant permission to
> install, run or modify it. Written permission is required; see [LICENSE](LICENSE) and the contact route it names.

**Start here:** [Quick Start](applications/local_workspace_application/docs/product/QUICKSTART.md) -
prerequisites and steps, available to readers who hold permission.

| I want to | Go to |
|-----------|-------|
| Try it | Quick Start (above) |
| Build with it | [Builder Quick Start](docs/project/builders/BUILDER_QUICKSTART.md) |
| Understand it | [Why Intergrax](docs/project/overview/WHY_INTERGRAX.md) |
| See the evidence | [Proofs](docs/project/proofs/PROOFS.md) |
| Collaborate | [Documentation map](docs/project/community/PUBLIC_DOCUMENTATION_MAP.md) |
```

The block states no durations, no platform support and no production readiness, and references no branch.

## 10. Immediate corrections (candidates, not performed here)

Candidates for DXA-03 and DXA-05, to be applied under those tasks:

- Add the permission notice to the LKW Quick Start and align README L244 with the LICENSE (DXA-F02).
- Replace `main` branch references in the Builder Quick Start L50, L59 (DXA-F04).
- Reduce the proprietary notice in the README from three repetitions to one clear statement plus the licence section
  (DXA-F08).
- Qualify the platform sentence at README L244 to match LKW Quick Start L166 until DXA-07 records results (DXA-F05).
- Repository homepage pointing at `main` is a GitHub setting; it is routed to DXA-12 and not changed here (DXA-F04).

This audit changes none of them.

## 11. Licensing findings (input to DXA-06)

No legal advice. No change to rights is made or proposed here.

- LICENSE section 2 grants no general licence to run protected materials; section 3 states viewing, forking or
  cloning is not permission to run; section 9 provides the contact route for written permission.
- README L244 and LKW Quick Start (no notice) are inconsistent with these sections; Builder Quick Start L3-9 is
  consistent.
- GitHub reports licence `NOASSERTION`, which is expected for a custom licence; the repository description states the
  position.
- Options for DXA-06 to evaluate, without recommendation of a rights change: keep the existing permission-request
  model with a clearer route; a restricted evaluation permission. Any change to rights needs a Project Owner decision
  and legal review.
- Consistency requirements: LICENSE, README, both Quick Starts and documentation notices must state one position.

## 12. Inputs for downstream tasks

### 12.1 Inputs for DXA-02 (Positioning & Messaging)

- Findings DXA-F03 and the C1 score evidence (section 7.3).
- Benchmark patterns: a short category line (langchain L12), a fit check (agent-framework L31-38), an explicit "what
  this repository contains" (temporal L64).
- Constraint from the roadmap: no unsupported superiority or production-readiness claims; the repository's own
  non-claims document is PROOFS.md L198.

### 12.2 Inputs for DXA-03 (README Redesign)

- Findings DXA-F01, F02, F05, F08; information architecture in section 9; the illustrative opening.
- Rendered measurements in section 4 as the before-state for validating the Quick Start position.
- Benchmark patterns: Quick Start within the first ~30 lines (langchain L29-40), table of contents and telemetry
  disclosure where relevant (crewAI), capability-to-docs table (agno L60-72), troubleshooting table
  (agent-framework).
- The existing licence position applies until DXA-06 resolves.

## 13. Limitations

- Single assessor; heuristic scoring without inter-rater checks.
- Point-in-time: GitHub state and renderings were observed on 2026-12-06 and will change.
- Operating systems: no Quick Start was executed for this audit; no platform was tested.
- Rendered measurements cover desktop and mobile light rendering in one browser; dark mode was not observed.
- Benchmark C4 and C5 judged from README source, not rendered pages; benchmark time claims were not tested.
- Traffic data are aggregate, include likely automation, and carry no attribution; no individual funnel is inferred.
- External feedback is a single anecdotal signal with no recorded sender identity.
- No user study was performed.
- The agent-framework star figure is anomalous and not interpreted.

## 14. Sources

Repository pages pinned to full 40-character commit SHAs (observed 2026-12-06):

- <https://github.com/langchain-ai/langchain/tree/92755211c7b991226b0ff42dfdfffce1b5c7968f>
- <https://github.com/langchain-ai/langgraph/tree/1947e3b58703d9a1f62db6a29af3376c44ad0c25>
- <https://github.com/crewAIInc/crewAI/tree/4a8b2e56c9d81348f1cfc2eea899eb3e6c079946>
- <https://github.com/microsoft/autogen/tree/8390985108cb1e3881f5f7297765758d8ad2540c>
- <https://github.com/microsoft/agent-framework/tree/567e4d458b59b83ac9b19088a43a2853094c6df1>
- <https://github.com/agno-agi/agno/tree/1999ff790dae5748c7c1674a96d8fba2a2abcf5b>
- <https://github.com/temporalio/temporal/tree/c973d3f23eacddea94d872aad63335fc4008d59c>

Internal files at the baseline commit:

- [README.md](../../../../../README.md)
- [LICENSE](../../../../../LICENSE)
- [LKW Quick Start](../../../../../applications/local_workspace_application/docs/product/QUICKSTART.md)
- [Builder Quick Start](../../../../../docs/project/builders/BUILDER_QUICKSTART.md)
- [Public documentation map](../../../community/PUBLIC_DOCUMENTATION_MAP.md)
- [Proof library](../../../proofs/PROOF_LIBRARY.md)
- [Proofs](../../../proofs/PROOFS.md)
- [Why Intergrax](../../../overview/WHY_INTERGRAX.md)
- [Master Roadmap](../DEVELOPER_EXPERIENCE_AND_ADOPTION_ROADMAP.md)

Repository metadata (stars, forks, traffic, topics, community profile, `main` comparison) comes from the GitHub API on
2026-12-06; raw traffic JSON is retained as a session artifact outside the repository.
