<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Token Optimization - Multi-layer Feature Architecture

**Status:** Implemented foundation and execution engine; **TOKEN-10E ACCEPTED / CLOSED**; **TOKEN-10F ACCEPTED / CLOSED**; **TOKEN-10F-EVIDENCE-EXTENSION ACCEPTED / CLOSED**; **TOKEN-10G CLOSED**; **TOKEN-10H CLOSED / NOT QUALIFIED**; **TOKEN-10I BLOCKED_HARDWARE_CAPACITY_FINAL**.
**Feature plan (1:1):** [`../plan/TOKEN_OPTIMIZATION.md`](../plan/TOKEN_OPTIMIZATION.md)
**Source audit instruction:** [`../../../audit_results/2026-08-18/TOKEN_OPTIMIZATION.md`](../../../audit_results/2026-08-18/TOKEN_OPTIMIZATION.md)
**Primary anchor domain:** `CONTEXT_ENGINEERING`
**Related domains:** `LLM_ADAPTERS`, `TOOLS`, `MEMORY`, `RAG`, `OBSERVABILITY`, `UNIFIED_EXECUTION_RUNTIME`, `AGENT_CONTRACTS_AND_ASSEMBLY`, `ADAPTIVE_HARNESS_INTELLIGENCE`

**Main engine guide:** [`../token_optimization/README.md`](../token_optimization/README.md)

---

## Cursor read scope (token budget)

**Do not read this entire file in one session** (TOKEN_OPTIMIZATION feature architecture).

- **Implement / audit default:** §1–§8 engine lifecycle, mechanisms, and extensibility. **On demand (one max):** [`architecture/satellites/TOKEN_OPTIMIZATION_domain_architecture_cross_references.md`](satellites/TOKEN_OPTIMIZATION_domain_architecture_cross_references.md).
- **Plan hub:** [`../plan/TOKEN_OPTIMIZATION.md`](../plan/TOKEN_OPTIMIZATION.md) read-scope block only.
- **Satellites:** at most **one** `architecture/satellites` file per session unless RESUME cites more.

---

## Architecture satellites (read on demand)

Large cross-domain sync registers moved out of the hub to reduce Cursor context use.
Load **only** the satellite matching your task.

| Satellite | Contents |
|-----------|----------|
| [`satellites/TOKEN_OPTIMIZATION_domain_architecture_cross_references.md`](satellites/TOKEN_OPTIMIZATION_domain_architecture_cross_references.md) | domain architecture cross-reference map and sync checklist |

> **Cursor context budget:** read hub read-scope block + **at most one** satellite per session.

---

## 1. Purpose

Token Optimization is a multi-layer Intergrax platform capability that minimizes unnecessary token usage while preserving correctness, safety, provenance, auditability, and developer control.

It is not a prompt-only brevity mode or a generic prompt-shortening feature. It is a **source-aware**, **measurable**, and **auditable** runtime-controlled token economy capability spanning:

```text
input
  → context assembly
  → memory
  → RAG
  → tool schemas
  → model routing signals
  → output shaping
  → telemetry and receipts
```

Strategic product statement:

```text
Intergrax provides runtime-controlled token economy for governed AI agents.
```

### Platform dependency direction

Token Optimization is a universal Tier-0/runtime platform capability consumed by any application. **LKW** is a later product client and product proof - it must not own or duplicate Token Optimization mechanisms.

```text
Tier-3 application (including LKW)
  → public Token Optimization contracts
  → intergrax/runtime/token_optimization
  → LLMAdapter / provider adapter
```

Forbidden:

```text
intergrax/runtime/token_optimization → applications/local_workspace_application
```

The universal runtime must not import, reference, or special-case LKW.

**Research basis (architectural inspiration only):** cache-aware prompt assembly was informed by [Viktor prompt-caching design analysis](https://viktor.com/research/how-we-built-viktor-around-prompt-caching). Intergrax uses platform-owned terminology (`cache-stable prompt assembly`, `stable prefix`, `dynamic tail`, `provider prefix-cache reuse`, `cache-aware optimization`, `in-cache compaction`, `universal Token Optimization proof`) - not “VIKTOR algorithm/cache/runtime”.

---

## 2. Documentation placement

Token Optimization is documented as a multi-layer feature, not as a new architecture domain by default.

It therefore lives under:

```text
docs/project/capabilities/architecture/TOKEN_OPTIMIZATION.md
docs/project/capabilities/architecture/satellites/
docs/project/capabilities/plan/TOKEN_OPTIMIZATION.md
docs/project/capabilities/plan/satellites/
```

Feature hubs are Cursor entry points. Satellites hold bulky cross-domain sync registers and are in `.cursorignore` - load with explicit `Read` or `@` only.

The feature coordinates updates across existing domain pairs:

```text
docs/project/architecture/<DOMAIN>.md
docs/project/maintainers/plans/<DOMAIN>.md
```

Do not create `docs/project/maintainers/plans/TOKEN_OPTIMIZATION.md` unless Token Optimization is later promoted into a full domain with a matching `docs/project/architecture/TOKEN_OPTIMIZATION.md`.

---

## 3. Design principles

| Principle | Meaning |
|----------|---------|
| Budget-first | Every LLM call has explicit input/output budget semantics. |
| Quality-preserving | Savings are invalid if answer quality or safety drops below threshold. |
| Policy-governed | Compression can be disabled, downgraded, or scoped by runtime policy. |
| Step-aware | Different execution steps may use different context/output profiles. |
| Source-aware | RAG, memory, tools, history, attachments, and policy text compress differently. |
| Protected regions | Code, paths, URLs, API names, errors, IDs, hashes, dates, and warnings are preserved. |
| Observable | Every optimization is measurable and auditable. |
| Reversible where persistent | Persistent compression uses staging, validation, receipts, and rollback metadata. |
| Fail-safe | Validation failure falls back to original content or lower compression. |
| No silent degradation | Dropped/compressed content is reflected in provenance or receipts. |

---

## 4. Capability boundaries

### 4.1 In scope

- input token budgeting,
- output token budgeting,
- context assembly efficiency,
- structural and semantic context compression,
- memory summary compression,
- tool description/schema presentation optimization,
- output verbosity policy,
- token-aware model routing signals,
- token savings telemetry,
- compression receipts,
- token-vs-quality regression gates,
- policy-governed compression safety.

### 4.2 Out of scope

- direct control of private model reasoning tokens,
- private chain-of-thought compression,
- executable code mutation,
- strict JSON schema semantic rewrite,
- removal of required audit evidence,
- replacement of RAG ranking,
- replacement of memory lifecycle management,
- replacement of LLM adapter token counting,
- replacement of model routing.

---

## 5. Domain ownership matrix

| Domain | Responsibility |
|--------|----------------|
| `CONTEXT_ENGINEERING` | Owns `ContextPackOptimizer`, source-aware context compression, post-compression token recalculation, provenance links to receipts, and fallback behavior. |
| `LLM_ADAPTERS` | Provides tokenizer-consistent counting, context window metadata, output budget metadata, usage accounting, and cost/latency signals. Token Optimization consumes these signals and must not create a parallel tokenizer. |
| `TOOLS` | Owns `ToolSchemaOptimizer` and compact tool catalog presentation. |
| `MEMORY` | Owns `MemorySummaryCompressor`, safe persistent compression, rollback metadata, and memory receipt storage. |
| `RAG` | Allows post-retrieval/post-ranking chunk compression where citations and grounding remain intact. |
| `OBSERVABILITY` | Owns token optimization telemetry, metrics, diagnostic payloads, spans, and savings attribution. |
| `UNIFIED_EXECUTION_RUNTIME` | Resolves runtime token policy, compression level, output profile, and safety bypass rules. |
| `AGENT_CONTRACTS_AND_ASSEMBLY` | Allows agent-level hints for output profile and context compactness without manual prompt assembly. |
| `ADAPTIVE_HARNESS_INTELLIGENCE` | Later learns optimal budgets and compression strategies from telemetry. |

---

## 6. Runtime component placement

Token Optimization uses shared contracts plus domain-owned adapters. The shared package owns policy, receipts, validation, and telemetry contracts; domain packages own the domain-specific integration points.

| Component | Planned module | Owner | Notes |
|-----------|----------------|-------|-------|
| `TokenOptimizationPolicy` | `intergrax/runtime/token_optimization/contracts.py` | `UNIFIED_EXECUTION_RUNTIME` + feature | Top-level policy envelope: input budget, output policy, compression level, protected regions, validation, telemetry. |
| `OutputPolicy` / `OutputPolicyResolver` | `intergrax/runtime/token_optimization/output_policy.py` | `UNIFIED_EXECUTION_RUNTIME` | Runtime-selected output profile; not prompt-only wording. |
| `CompressionReceipt` | `intergrax/runtime/token_optimization/receipts.py` | feature + `OBSERVABILITY` | Shared receipt contract used by context, tools, memory, and telemetry. |
| `ProtectedRegionValidator` | `intergrax/runtime/token_optimization/protected_regions.py` | feature | Exact-preservation validator for code, paths, URLs, API names, enum values, hashes, dates, warnings, and schema-sensitive regions. |
| `TokenOptimizationTelemetryEmitter` | `intergrax/runtime/token_optimization/telemetry.py` | `OBSERVABILITY` | Emits domain signal / diagnostic payload + counters through HOS, not a private telemetry bus. |
| `TokenOptimizer` | *Design slice, not present:* no `TokenOptimizer` class or `intergrax/runtime/token_optimization/optimizer.py` exists in the tree | feature | Thin policy-driven orchestrator for safe text optimization; domain integrations call it. |
| `ContextPackOptimizer` | `intergrax/runtime/token_optimization/context_pack.py` | `CONTEXT_ENGINEERING` | Runs after rank/budget and before format/preflight. |
| `ToolSchemaOptimizer` | `intergrax/runtime/token_optimization/tool_schema.py` | `TOOLS` | Produces compact LLM-facing tool catalog view without mutating schema semantics. |
| `MemorySummaryCompressor` | `intergrax/memory/summary_compressor.py` | `MEMORY` | Persistent summary compression with staging, validation, receipt, and rollback metadata. |
| `TokenRegressionBenchmarkRunner` | `intergrax/runtime/token_optimization/regression.py` | `OBSERVABILITY` + feature | Token-vs-quality benchmark helper; CI scripts consume it. |

No Tier-2 agent may import these internals directly for prompt assembly. Agents may declare hints through contracts; runtime/profile layers resolve effective policy.

---

## 7. Core capability model (conceptual; policy names without a class in code are not implemented)

```text
TokenOptimizationPolicy
  ├─ InputBudgetPolicy
  ├─ OutputPolicy
  ├─ CompressionPolicy
  ├─ ToolCatalogOptimizationPolicy
  ├─ MemoryCompressionPolicy
  ├─ ProtectedRegionPolicy
  ├─ ValidationPolicy
  └─ TelemetryPolicy
```

### 7.1 Planned shared contracts

```python
@dataclass(frozen=True, slots=True)
class TokenOptimizationRequest:
    run_id: str
    step_id: str | None
    source_type: str
    content: str
    policy: TokenOptimizationPolicy
    model_id: str | None = None
    provider: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class TokenOptimizationResult:
    content: str
    receipt: CompressionReceipt
    validation: TokenOptimizationValidation
    telemetry: TokenOptimizationTelemetry
    fallback_used: bool = False
```

```python
@dataclass(frozen=True, slots=True)
class OutputPolicy:
    profile: OutputProfile
    max_output_tokens: int | None
    require_sections: tuple[str, ...] = ()
    forbid_sections: tuple[str, ...] = ()
    preserve_exact: tuple[str, ...] = ()
```

```python
@dataclass(frozen=True, slots=True)
class CompressionReceipt:
    receipt_id: str
    run_id: str | None
    step_id: str | None
    source_type: str
    strategy: str
    lossy: bool
    original_hash: str
    compressed_hash: str
    original_tokens: int
    compressed_tokens: int
    saved_tokens: int
    saved_ratio: float
    protected_regions_count: int
    validation_status: str
    quality_score: float | None = None
    fallback_used: bool = False
```

The first implementation slice must define these as stable contracts before deeper context/tool/memory integrations depend on them.

---

## 8. Token Optimization Engine lifecycle, mechanisms, and extensibility

The **Token Optimization Engine** is a policy-governed orchestrator, not a single hard-coded compressor. It coordinates classification, policy resolution, mechanism selection, protected-region handling, token measurement, validation, receipts, observability, and safe fallback across domain-owned adapters and optional plugins.

Platform capability model:

```text
Token Optimization Engine
=
source-aware optimization
+ protected-region validation
+ compression receipts
+ fallback
+ telemetry
+ evals/regression gates
+ measurable savings
```

Different source categories require different optimization strategies. The engine classifies content and routes to domain-owned adapters; it does not apply one generic compression algorithm across all sources.

| Source category | Optimization strategy | Safety rule |
|-----------------|----------------------|-------------|
| `tools` | Compact LLM-facing schema/catalog view | No schema semantics mutation; canonical `ToolContract` immutability |
| `context` / `RAG` | Structural/light compression after ranking | Provenance and evidence preservation; citation/grounding checks |
| `memory` | Staged persistent summary compression | Validation and rollback metadata before any live overwrite |
| `output` | Runtime output shaping (verbosity, section structure) | Shapes model completion length - not source compression |
| `policy` / `legal` / `security` text | Exact preservation or explicit opt-in only | No silent lossy compression unless policy explicitly allows |

**Semantic validation / LLM-as-a-Judge (forward-looking, not implemented today):** future regression and evals gates (for example TOKEN-6B) may use semantic validation or LLM-as-a-Judge to assess lossy/semantic compression quality across measured workflows. That layer must **not** replace deterministic protected-region validation or source-specific structural validation in the optimization path. First implementation slices use deterministic validators only; semantic judges belong to the regression/evals layer, not to helper-only compressors.

### 8.1 Engine lifecycle

#### Per-mechanism optimization lifecycle (implemented)

```text
input/source payload
  → classify content/source type
  → resolve token optimization policy
  → select mechanism and strategy
  → detect protected regions
  → estimate or read baseline token count
  → apply optimization
  → re-count optimized tokens
  → validate protected regions and safety rules
  → build receipt / measurement record
  → emit observability signal through HOS or approved domain-signal path
  → return optimized payload or fallback to original
```

Rules:

- policy resolution happens before any lossy or structural change,
- baseline token counts use the existing LLM adapter token path when available; the engine must not create a second tokenizer,
- validation failure must fallback to the original payload or a safer/lower optimization level - never return silently degraded content,
- every applied optimization produces a receipt or explicit bypass/fallback record when measurement is enabled,
- observability emission uses the Harness Observability Spine or an approved domain-signal path only.

#### Cache-aware universal runtime lifecycle (TOKEN-10 - planned orchestration)

Canonical end-to-end lifecycle shared by **universal proof mode** and **application runtime mode**. Both entry modes use the same production contracts and runtime path; the proof runner must not implement an alternative Token Optimization engine.

```text
operator/application configuration
  → resolve provider, model, policy and proof/runtime profile
  → assemble stable prefix
  → assemble deterministic stable tool envelope
  → append dynamic tail
  → validate prefix and append-only invariants
  → invoke provider adapter
  → read provider cache capability and usage signals
  → invoke Token Optimization LLM router
  → select one approved configuration ID
  → compile configuration deterministically
  → evaluate cache-aware execution gate
  → RUN / DEFER / BYPASS / REQUIRE_REVIEW
  → create fresh built-in/plugin registry
  → run deterministic Token Optimization pipeline
  → validate protected regions and source rules
  → build receipts and per-layer measurements
  → attribute content reduction separately from cache reuse
  → emit approved observability signals
  → return optimized payload or safe fallback
```

**TOKEN-8** through **TOKEN-9** closed the deterministic execution engine and LLM router. **TOKEN-10** wires cache-stable assembly, provider prefix-cache signals, cache-aware orchestration, in-cache compaction policy, and the universal proof harness into this lifecycle.

### 8.2 Mechanism catalog (source-category names describe the model; those without a counterpart in code are planned)

Each mechanism class below is a **policy-selectable optimization surface**. Savings must be measured, when applicable, as:

```text
baseline_tokens
optimized_tokens
saved_tokens
saved_ratio
```

Not every mechanism belongs in the first public proof. The first proof should prioritize mechanisms that are measurable, safe, and easy to validate (see §8.7).

| Mechanism | What it optimizes | Typical source/category | Expected measurable metric | Safety risk | Required validator / guardrail | Likely implementation phase | First public proof candidate |
|-----------|-------------------|-------------------------|----------------------------|-------------|-------------------------------|------------------------------|------------------------------|
| Tool output compaction | Verbose tool results, logs, and command output replayed into context | `tool_result`, terminal/log output | `saved_tokens` on tool-result category | High - may drop errors, paths, IDs | Protected-region validator; exact error/path preservation | TOKEN-4 light + domain hooks | **Yes** - primary proof candidate |
| Terminal/log/test-output filtering | Noisy shell, CI, and test transcripts | `terminal_output`, `test_output` | `saved_tokens` on filtered transcript category | Medium - may hide failure signals | Extractive filter rules; protected-region validator; fallback on ambiguity | TOKEN-4 / application hooks | Later - after tool-output compaction proves receipts |
| Tool catalog/schema compaction | LLM-facing tool descriptions and catalog prose | `tool_catalog` | `saved_tokens` on tool-catalog category | Medium - must not alter schema semantics | Schema-preservation validator; canonical `ToolContract` immutability | TOKEN-3 | **Yes** - primary proof candidate |
| RAG/context-pack light compression | Retrieved evidence fragments after ranking | `context_pack`, `rag_chunk` | `saved_tokens` on RAG/evidence category | High - may break citations/grounding | Citation/grounding checks; protected-region validator; ranking-before-compression rule | TOKEN-4 light | **Yes** - light/structural only |
| Memory/context pruning | Low-value history, duplicate blocks, stale summaries | `memory`, `history` | `saved_tokens` on memory/history category | High - persistent loss risk | Staging + rollback; receipt; protected-region validator; quality gate | TOKEN-5 | No - gated until regression gates exist |
| Cache alignment / stable prompt prefixing | Repeated stable prefixes across steps/runs | `prompt_prefix`, `system_policy` | Cache-hit / prefix-stability signal + `saved_tokens` where measurable | Low when prefix-only | Prefix immutability check; no mutation of dynamic tail | TOKEN-2 / TOKEN-6 | **Yes** - where cache/prefix savings are measurable |
| Output policy / verbosity shaping | Model completion length and section structure | `model_output` | `output_tokens` vs budget; `saved_tokens` on output category | Medium - may reduce audit clarity | OutputPolicyResolver; high-risk bypass; explicit profile comparison | TOKEN-2 | **Yes** - only where baseline/optimized comparison is explicit |
| Structured data compression | JSON/YAML/tabular blobs in context | `structured_data` | `saved_tokens` on structured-data category | Medium - schema-sensitive | Schema-shape preservation; protected keys/enums | TOKEN-4 extension | Later |
| Reversible machine-to-machine representation | Machine-facing payloads that can be re-expanded | `m2m_payload` | `saved_tokens` with reversibility flag | Low–medium - expansion contract must hold | Reversibility validator; round-trip check | TOKEN-4 / plugin | Later - plugin-friendly |
| Retrieval-on-demand instead of full replay | Full document/chunk replay replaced by retrieval handles | `document_replay`, `chunk_replay` | `saved_tokens` on replay category | Medium - grounding risk | Retrieval handle integrity; citation checks | TOKEN-4 / RAG integration | Later |
| Deduplication and repeated-context suppression | Repeated paragraphs, tool prose, and duplicate evidence | `context_pack`, `history`, `tool_catalog` | `saved_tokens`; `input_tokens_after_dedup_total` | Low–medium - ordering/semantics | Dedup provenance; mandatory-fragment preservation | TOKEN-4 light | **Yes** - when provenance is recorded |

### 8.3 Strategy / algorithm taxonomy

**Sequencing roadmap:** [`../plan/TOKEN_OPTIMIZATION.md`](../plan/TOKEN_OPTIMIZATION.md) §TOKEN-OPT-3A defines the stronger-optimizer rollout order, per-algorithm measurement expectations, and savings attribution rules. Do not build one monolithic stronger optimizer; introduce each strategy as a separate measurable platform step.

Strategies are the algorithms a mechanism may apply. A single mechanism may compose multiple strategies under policy control.

| Strategy type | Lossless | Lossy | Reversible | Measurement-only | Policy-only | Requires protected-region validation | Requires quality/regression benchmark | Safe for initial proof | Experimental |
|---------------|----------|-------|------------|------------------|-------------|--------------------------------------|---------------------------------------|--------------------------|--------------|
| Lossless normalization | Yes | No | Yes | No | No | Yes | No | **Yes** | No |
| Lossless structural compression | Yes | No | Yes | No | No | Yes | Light | **Yes** | No |
| Deduplication | Yes | No | Partial | No | No | Yes | Light | **Yes** | No |
| Extractive filtering | Partial | Partial | No | No | No | Yes | Yes | Later | No |
| Schema minimization | Yes | No | Yes | No | No | Yes | Yes | **Yes** | No |
| Ranking/pruning | No | Yes | No | No | No | Yes | Yes | No | No |
| Cache-prefix stabilization | Yes | No | Yes | No | No | Light | No | **Yes** | No |
| Safe lossy summarization | No | Yes | No | No | No | Yes | **Yes** | No | No |
| Semantic compression | No | Yes | No | No | No | **Yes** | **Yes** | No | **Yes** |
| Reversible M2M encoding | Yes | No | **Yes** | No | No | Yes | Light | Later | No |
| Retrieval-on-demand | Partial | Partial | Partial | No | No | Yes | Yes | Later | No |
| Output verbosity shaping | Partial | Partial | No | No | **Yes** | Light | Yes | **Yes** - explicit comparison only | No |

Rules:

- aggressive lossy or semantic compression must **not** be enabled by default before protected-region validation, receipts, telemetry, and regression gates exist,
- `measurement-only` and `policy-only` strategies may run without mutating payload content,
- experimental strategies require an explicit `experimental` profile and operator opt-in.

### 8.3.1 Cache-prefix stabilization

**Status:** helper-level contracts and policy **Done / Closed** (`TOKEN-OPT-5A`–`TOKEN-OPT-5E`). Runtime wiring, provider prefix-cache integration, cache-aware orchestration, and universal proof are planned under **TOKEN-10** (`TOKEN-10B`–`TOKEN-10H`).

**Detailed supporting contract:** [`TOKEN_OPTIMIZATION_CACHE_PREFIX_STABILIZATION.md`](TOKEN_OPTIMIZATION_CACHE_PREFIX_STABILIZATION.md).

Cache-prefix stabilization defines a provider-cache-aware optimization surface. Prompt caching is a **cost/latency optimization**, not content reduction. It is a **first-class Token Optimization surface** and must be measured separately from content-reduction strategies.

**Provider semantics distinction (mandatory):**

| Model | What it provides | What it does not provide |
|-------|------------------|--------------------------|
| Claude-style managed provider prompt caching | Explicit cache breakpoints, billing discounts where offered, provider TTL semantics | Identical behavior on self-hosted runtimes |
| vLLM self-hosted automatic prefix caching | Repeated KV-prefix reuse, lower repeated prefill work, cached-token reuse where exposed, prefix-cache hit metrics | Managed-provider billing discounts, Anthropic `cache_control`, guaranteed retention |
| Content-reduction optimization | Fewer input tokens via dedup/packing/filtering | Provider KV reuse or cache-hit pricing |

Do not claim vLLM provides Claude billing discounts or identical TTL semantics. Use official vLLM documentation for technical claims; do not hard-code release numbers or CLI flags in this architecture - version pinning belongs to implementation tasks.

#### Stable prefix and dynamic tail

Prompt assembly must treat **stable prefix** and **dynamic tail** as separate zones.

The stable prefix may contain:

```text
system policy
stable agent role
stable runtime conventions
stable safety instructions
stable model-facing tool envelope
stable product rules
intentionally cacheable long-lived thread context
```

The dynamic tail contains:

```text
current user request
current tool results
fresh RAG evidence
new attachments or source payloads
current run and step metadata
timestamps
trace IDs
request IDs
transient diagnostics
dynamic tool availability data
current optimization request data
```

The stable prefix must **not** contain volatile values such as:

```text
wall-clock timestamps
run_id
trace_id
request_id
random IDs
provider-generated metadata
per-step diagnostic counters
per-request user text
fresh retrieved evidence
dynamic source payloads
ephemeral tool results
```

```text
Dynamic content belongs in the prompt tail, not in the stable prefix.
```

Where provider cache reuse is intended, the stable prefix must be **byte/token stable**.

#### Hard invariants (runtime - TOKEN-10B)

For requests expected to share a cache prefix:

1. The stable prefix must be byte/token stable.
2. Stable block order must remain deterministic.
3. Stable block content must not be rewritten during the active cache window.
4. Dynamic data must not appear in the stable prefix.
5. New conversation content must be appended after the stable prefix.
6. Existing historical messages must not be silently reordered or rewritten.
7. Tool schemas must remain stable for the same effective tool set.
8. Prefix and tool-envelope fingerprints must be measurable.
9. Prefix invalidation must produce an explicit reason.
10. Cache stability is a runtime property, not only a test helper.

Existing helper-level contracts (`build_prefix_snapshot`, `evaluate_prefix_stability`, `preserves_append_only_prefix`) are extended by the production assembler in **`intergrax/runtime/token_optimization/prompt_assembly.py`** (**TOKEN-10B** - implemented / ready for review). Provider cache integration is **TOKEN-10C** (implemented / ready for review).

#### Append-only prompt/thread invariant

```text
When provider cache reuse is active, prompt/thread assembly should preserve already-sent cacheable prefix blocks and append new information after them.
```

**Cache-safe behavior:**

```text
append new information
preserve byte-stable already-sent prefix
preserve ordering of cacheable blocks
keep dynamic per-step data after the cacheable prefix
```

**Cache-hostile behavior:**

```text
rewriting old thread messages
reordering historical blocks
inserting timestamps/run IDs/trace IDs into the prefix
regenerating tool catalog text differently per step
compacting hot cacheable prefix blocks while cache value is still high
```

#### Tool-surface cache-stability rule

Tool optimization has two independent objectives:

```text
1. reduce the model-facing tool catalog size
2. preserve a deterministic cache-stable tool envelope
```

Canonical rules:

- canonical `ToolContract` objects remain immutable;
- model-facing exported schemas are deterministic;
- identical effective tool sets produce identical ordered tool envelopes;
- tool order cannot depend on non-deterministic registry iteration;
- descriptions and schemas cannot contain per-request metadata;
- dynamic availability reasons do not belong in the stable prefix;
- the effective tool-set fingerprint must be reported;
- a changed effective tool set explicitly invalidates the cache identity;
- a smaller but unstable tool catalog may be worse than a slightly larger stable catalog.

Native tool calling remains valid when its exposed tool envelope is deterministic and cache stable. Intergrax does not require copying any external SDK-in-sandbox tool model.

Boundary:

- `ToolSchemaOptimizer` must **not** mutate canonical `ToolContract` definitions.
- Future compact tool views must be **deterministic**, **cache-stable for the same effective tool set**, and **separate from per-request tool metadata**.

#### Provider ownership boundary

| Owner | Responsibility |
|-------|----------------|
| `LLM_ADAPTERS` | Provider-specific prompt-cache capabilities; automatic prefix caching support; explicit cache breakpoints where applicable; provider cache keys; provider retention or TTL data where available; session or replica affinity requirements; provider request parameters; provider cache usage mapping; cached-token accounting; provider-specific latency and cost interpretation; provider health and capability discovery |
| `TOKEN_OPTIMIZATION` | Cache-stable prompt strategy; stable prefix and dynamic tail contracts; append-only policy; tool-envelope stability requirements; cache-aware execution policy; separation of cache reuse and content reduction; orchestration of provider signals with the deterministic pipeline; proof configuration and proof evaluation; receipts and safe reports; application-neutral integration contract |
| `OBSERVABILITY` | Approved domain-signal/HOS emission; cache hit/miss/invalidation metrics; content-reduction metrics; proof/run attribution; no private Token Optimization telemetry bus |

Token Optimization must **not** create:

```text
a second tokenizer
a private vLLM HTTP client outside LLM_ADAPTERS
a parallel provider abstraction
hidden provider-cache configuration
a private cache metrics exporter
provider-specific logic inside LKW
```

Provider-cache attribution must be measured separately from content-reduction savings. Provider integration rows: `TOKEN-LLM-2`, `TOKEN-LLM-3` in [`docs/project/maintainers/plans/LLM_ADAPTERS.md`](../../maintainers/plans/LLM_ADAPTERS.md). Runtime wiring: **TOKEN-10B**–**TOKEN-10D**.

#### Cache attribution vocabulary

**Content reduction** (separate family):

```text
baseline_input_tokens
optimized_input_tokens
content_saved_tokens
content_saved_ratio
content_saved_chars
content_reduction_strategy
per_layer_saved_tokens
per_layer_saved_chars
```

**Provider prefix-cache reuse** (separate family):

```text
prompt_tokens
cached_input_tokens
uncached_input_tokens
prefix_cache_queries
prefix_cache_hits
cache_hit_ratio
prefix_hash
prefix_stability_status
cache_invalidation_reason
prefill_duration
time_to_first_token
total_duration
```

Rules:

- do not add cached tokens to content-saved tokens;
- do not double-count per-layer savings when computing the final aggregate;
- do not claim a price saving from vLLM unless the proof has an explicit hardware/cost model - the first proof may claim measured compute reuse and latency/prefill improvement only.

#### Cache-aware compaction timing

Content compaction is not always beneficial when prompt caching is active.

```text
A compaction step that rewrites a hot cached prefix may destroy more value than it saves.
```

Future compaction policy must compare:

```text
estimated content-reduction benefit
estimated cache invalidation cost
```

**Prefer:**

```text
filtering dynamic tool/log output before it becomes stable prefix
packing/reducing dynamic tail content
preserving hot cacheable prefix while cache value is high
compacting cold or idle thread history
```

**Avoid:**

```text
rewriting stable prefix during active multi-step runs
semantic summarization of hot cacheable history
repacking old thread history on every step
changing stable tool catalog formatting per request
```

##### Cache-aware compaction timing policy

`TOKEN-OPT-5E` adds a provider-neutral helper/policy layer that decides whether compaction should **RUN**, **DEFER**, **BYPASS**, or **REQUIRE_MANUAL_REVIEW**.

**TOKEN-10D** places this decision in the real orchestration path and is **accepted / closed** in the provider-neutral runtime-contract scope. **TOKEN-10D-1** implemented `CacheAwareTokenOptimizationOrchestrator` as the runtime consumer. **TOKEN-10D-2** adds provider-neutral cache signal normalization. **TOKEN-10D-3** composes reconciliation, normalization, and orchestration behind one controlled entrypoint:

```text
LLM adapter → typed usage (LLMAdapterResponse)
  → PromptCacheUsageSnapshot extraction
  → evidence reconciliation with PromptCacheAttribution
  → normalize_cache_aware_compaction_signals()
  → CacheAwareCompactionTimingInput
TokenOptimizationLLMRouter.route()
  → CacheAwareTokenOptimizationOrchestrator.orchestrate()
  → decide_cache_aware_compaction_timing()
  → TokenOptimizationLLMRouter.execute_routed() only on RUN
```

**Ownership:** LLM adapter contracts → typed cache evidence; TOKEN-10D-2 normalizer → provider-neutral timing input; TOKEN-10D-3 runtime → reconciliation and controlled composition; TOKEN-10D-1 orchestrator → router, timing gate, and pipeline control.

**Integration contract ownership:**

- public TOKEN-10D integration contract → `intergrax.runtime.token_optimization` package root
- application adoption → later application-owned wiring using public contracts

**Not implemented in TOKEN-10D:** TOKEN-10E in-cache compaction; TOKEN-10F proof harness; TOKEN-10G hard gates; TOKEN-10H public promotion; LKW integration; production auto-enable.

Router owns configuration selection; the gate owns execution timing; the pipeline owns deterministic transforms.

**Prefer RUN:** optimization affects only the dynamic tail; noisy tool/log output can be filtered before joining stable history; cold history can be compacted safely; prefix cache value is absent or no longer useful; protected-region and policy validation permit the operation.

**Prefer DEFER:** a hot stable prefix would be rewritten; prefix stability cannot be established; cache invalidation cost likely exceeds content-reduction value; required provider/cache signals are temporarily insufficient.

**Prefer BYPASS:** expected content reduction is negligible; no eligible configuration remains; policy disables optimization.

**Require review:** full-thread rewrite is requested; lossy compaction touches protected or semantically sensitive content; provider/cache state is ambiguous for a high-risk operation; policy explicitly requires review.

Do not claim mixed character/token estimates as measured savings.

Contracts and helper live under `intergrax/runtime/token_optimization` (`CacheAwareCompaction*` types and `decide_cache_aware_compaction_timing`). Decisions must not include raw prompt/thread content.

##### Advisory recommendation layer (`TOKEN-7A`)

`TOKEN-7A` adds a **recommendation-only**, policy-only advisory layer. Intergrax now has a policy-only advisory recommendation layer for Token Optimization posture. Recommendations are redaction-safe and non-auto-apply. Runtime/adaptive integration remains deferred.

Key properties:

```text
recommendation-only first - no autonomous production auto-apply
recommendations use redaction-safe scalar signals only
may suggest conservative/balanced profile, full context, strategy enable/disable,
  dynamic-tail reduction, cache-prefix preservation, or manual review
must not include raw prompt/context/evidence/tool output
must not compute token savings
runtime/adaptive integration remains deferred
```

Contracts and helper live under `intergrax/runtime/token_optimization` (`TokenOptimizationAdvisory*` types and `recommend_token_optimization_action`). Every recommendation keeps `auto_apply_allowed=False` and `raw_content_included=False`.

##### Advisory evaluation and reporting (`TOKEN-7B`)

`TOKEN-7B` adds a redaction-safe advisory evaluation and reporting layer on top of the policy-only recommender. Advisory reports evaluate recommendation outcomes, not runtime behavior. Reports use safe scalar fields only, must not include raw prompt/context/evidence/tool output, and must prove non-auto-apply status across evaluated cases. Runtime/adaptive integration remains deferred.

Key properties:

```text
evaluation/reporting only - no autonomous production auto-apply
deterministic per-case evaluation against expected action/reason/confidence
aggregate pass/fail/manual-review/insufficient-data/non-auto-apply/raw-content-safe counts
redaction-safe dict and text report formatters
must not include raw signal or recommendation objects in report output
must not include saved_tokens / optimized_tokens / baseline_tokens / compressed_tokens fields
runtime/adaptive integration remains deferred
```

Contracts and helpers live under `intergrax/runtime/token_optimization` (`TokenOptimizationAdvisoryEvaluation*` types, `evaluate_advisory_recommendation_case`, `evaluate_advisory_recommendation_cases`, `token_optimization_advisory_report_to_dict`, `format_token_optimization_advisory_report`).

##### Advisory policy-gated integration surface (`TOKEN-7C`)

`TOKEN-7C` adds a deterministic policy gate around the advisory recommender. Policy is explicitly passed in the request; no global config resolver, env resolver, or YAML config is added in this task.

Supported modes: `disabled`, `report_only`, `dry_run`, `review_only`, `advisory_allowed`. Recommendations may be blocked, returned as report-only, returned as dry-run, escalated to review, or marked recommendation-ready. Recommendation-ready still does not mean auto-apply; `auto_apply_allowed` remains `False`. Result serialization is redaction-safe.

Key properties:

```text
policy-gated integration only - no autonomous production auto-apply
policy is explicitly passed per request (no global/env/YAML resolver)
deterministic gate over recommend_token_optimization_action(...)
modes: disabled, report_only, dry_run, review_only, advisory_allowed
recommendations may be blocked, report-only, dry-run, review-required, or recommendation-ready
recommendation-ready remains non-auto-apply
redaction-safe dict and text result formatters
must not include raw signal or recommendation objects in serialized output
no runtime prompt assembly changes
no provider calls
no adaptive runtime integration
no observability/HOS emission
```

Contracts and helpers live under `intergrax/runtime/token_optimization` (`TokenOptimizationAdvisoryIntegration*` types, `evaluate_policy_gated_advisory_request`, `token_optimization_advisory_integration_result_to_dict`, `format_token_optimization_advisory_integration_result`).

##### Advisory policy presets and resolver (`TOKEN-7D`)

`TOKEN-7D` adds named advisory policy presets. Presets resolve deterministically to explicit `TokenOptimizationAdvisoryIntegrationPolicy` objects. Policy remains explicit and helper-level; no global config resolver, env resolver, or YAML config is added.

Supported presets: `disabled`, `report_only`, `dry_run_safe`, `review_first`, `advisory_allowed_safe`. Safe overrides may adjust only `allow_strategy_enable`, `allow_strategy_disable`, and `require_review_for_risky_recommendations`. Overrides cannot change `enabled`/`mode` or enable auto-apply. `auto_apply_allowed` remains `False`. Resolved policy serialization is redaction-safe.

Key properties:

```text
named advisory policy presets - deterministic resolver only
presets resolve to explicit TokenOptimizationAdvisoryIntegrationPolicy objects
policy is explicitly passed per request (no global/env/YAML resolver)
safe overrides adjust safety switches only (not enabled/mode/auto-apply)
auto_apply_allowed remains False
resolved policy serialization is redaction-safe
no runtime prompt assembly changes
no provider calls
no adaptive runtime integration
no observability/HOS emission
```

Contracts and helpers live under `intergrax/runtime/token_optimization` (`TokenOptimizationAdvisoryPolicyPreset`, `TokenOptimizationAdvisoryPolicyOverrides`, `TokenOptimizationAdvisoryPolicyResolution`, `resolve_token_optimization_advisory_policy`, `token_optimization_advisory_policy_resolution_to_dict`, `format_token_optimization_advisory_policy_resolution`).

#### In-cache compaction (**TOKEN-10E** - implementation complete / READY_FOR_REVIEW)

In-cache compaction is an explicitly policy-gated implementation phase. Cross-domain lifecycle
architecture is canonical in [`UNIFIED_CONTEXT_LIFECYCLE.md`](../../architecture/UNIFIED_CONTEXT_LIFECYCLE.md)
(**CTX-UCL-ARCH-1-R4**); integration profile in §8.10. **TOKEN-10E-ARCH-1** superseded.
**TOKEN-10E-1**, **TOKEN-10E-2**, **TOKEN-10E-3**, and **TOKEN-10E-4** are **ACCEPTED / CLOSED**. The
TOKEN-10E-CLOSEOUT-1 phase is **READY_FOR_REVIEW**: the first durable SQLite repository adapter,
tenant-scoped durable reservations, Memory/Session-owned immutable revision manifests, separate
active pointers, and transactional CAS activation are implemented and restart-tested.
Rollback execution, human-review UX, public production enablement, and automatic prior-artifact
invalidation remain out of scope.

Canonical architecture: [§8.10 Policy-governed in-cache compaction (TOKEN-10E)](.#810-policy-governed-in-cache-compaction-token-10e).

**Historical scope note:** `TOKEN-OPT-5A` intentionally excluded in-cache compaction. That boundary is superseded by **TOKEN-10E** planning - implementation remains future work.

### 8.4 Configuration model

External product configuration should expose a simple operator-facing switch:

```yaml
token_optimization:
  enabled: true
```

The platform must support richer policy-controlled configuration underneath, for example:

```yaml
token_optimization:
  enabled: true
  profile: conservative
  strategies:
    tool_output_compaction: true
    tool_schema_compaction: true
    context_pack_compression: light
    memory_compression: off
    cache_alignment: true
    output_policy: concise
  safety:
    protected_regions: strict
    fallback_on_validation_failure: true
    disable_for_audit_evidence: true
  measurement:
    emit_receipts: true
    emit_observability: true
    compare_baseline: true
```

**Profiles** (conceptual only - no runtime config files in this architecture slice):

| Profile | Intent |
|---------|--------|
| `off` | No optimization; measurement may still record baseline counts. |
| `measure_only` | Count and attribute tokens without mutating payloads. |
| `conservative` | Lossless/normalization, schema minimization, light dedup, cache alignment; no semantic compression. |
| `balanced` | Conservative plus light structural context compression and explicit output shaping. |
| `aggressive` | Broader pruning and lossy summarization where validators and regression gates pass. |
| `experimental` | Plugin or research strategies; never default in production proof paths. |

Effective policy is resolved by `UNIFIED_EXECUTION_RUNTIME` and may be downgraded by step risk, audit mode, or protected-region failures.

### 8.5 Plugin and extensibility model

Token optimization mechanisms, strategies, and algorithms behave like other platform extension points: **replaceable, policy-governed, observable, and contract-based**.

A developer with a proven third-party token optimizer should integrate through a shared platform contract and a thin adapter/plugin on their side - not by bypassing policy, validation, or telemetry.

**Plugin classes allowed:**

```text
built-in strategies
experimental strategies
application-specific strategies
provider-specific strategies
third-party optimization plugins
```

**Conceptual extension interfaces** (not implemented in this architecture slice):

```text
TokenOptimizationPlugin
TokenOptimizationStrategy
ContentClassifier
ProtectedRegionDetector
TokenEstimator
OptimizationPolicyResolver
OptimizationValidator
ReceiptBuilder
```

**Plugin contract responsibilities:**

- declare plugin id and version,
- declare supported source types,
- declare supported strategies,
- declare whether optimization is lossless/lossy/reversible,
- declare safety class,
- declare required validators,
- accept a `TokenOptimizationRequest`-like input,
- return a `TokenOptimizationResult`-like output,
- preserve or report protected regions,
- report baseline/optimized token counts when available,
- report fallback reason when optimization is rejected,
- produce or attach a receipt reference,
- emit no private telemetry outside approved platform paths.

**Plugin boundaries:**

- plugins must not bypass platform policy,
- plugins must not bypass protected-region validation,
- plugins must not mutate canonical tool contracts,
- plugins must not create private telemetry buses,
- plugins must not export raw prompts, raw documents, secrets, tool args, or raw RAG chunks,
- plugins must be observable through the Harness Observability Spine or approved domain-signal path,
- plugins must fallback safely when validation fails.

**Example third-party integration flow:**

```text
third-party optimizer
  → thin Intergrax adapter
  → shared TokenOptimizationPlugin contract
  → platform policy resolver
  → protected-region validator
  → receipt + observability
  → optimized payload or fallback
```

### 8.6 Benchmark and public claim model

Intergrax must **not** make global unsupported claims such as:

```text
saves 95% tokens everywhere
```

Public claims must be tied to measured workflows and validation status, for example:

```text
Up to 95% fewer tokens on measured tool-output-heavy workflows.
```

**Required claim fields:**

```text
workflow_id
workload description
baseline_tokens
optimized_tokens
saved_tokens
saved_ratio
model
provider
runtime profile
optimization profile
strategies applied
validation status
fallback status
quality/regression status
receipt references
known limitations
```

**Confidence levels:**

| Level | Use |
|-------|-----|
| `measured` | Baseline and optimized counts captured on the same workflow with receipts and validation - **only level allowed in public proof tables**. |
| `estimated` | Projected from partial categories or sampled steps; not for headline public claims. |
| `projected` | Model-based forecast without full workflow replay. |
| `not comparable` | Baseline and optimized runs differ in model, profile, or workload shape. |

Claims without `measured` confidence, passing validation, and receipt references must not appear in public proof artifacts.

### 8.7 First public proof mechanism selection

The **first canonical prefix-cache proof** is universal platform proof under **TOKEN-10F**–**TOKEN-10G**, not an LKW-local runner. LKW product proof (**LKW-PF6-A**–**C**) follows only after **TOKEN-10G** passes.

Universal proof should prefer safe and measurable mechanisms:

```text
tool catalog/schema compaction with stable tool envelope
RAG/context-pack light compression
cache-stable prefix assembly with vLLM prefix-cache reuse
output policy only where comparison is explicit
deterministic pipeline layers (dedup, extractive filter, packing)
```

Defer until protected-region validation, receipts, telemetry, regression gates, and explicit policy opt-in exist:

```text
deeper semantic compression
persistent memory compression
in-cache compaction (TOKEN-10E)
aggressive lossy strategies
experimental third-party plugins without full validator coverage
```

LKW proof workflows **LKW-TOK-W1**–**W4** (see [`../plan/TOKEN_OPTIMIZATION.md`](../plan/TOKEN_OPTIMIZATION.md) §LKW-PF6-0) apply to **LKW-PF6** product proof after universal platform proof closes.

### 8.8 vLLM universal prefix-cache proof runtime (**TOKEN-10C**)

**Status:** **Implemented / Ready for review**.

vLLM is the first canonical self-hosted runtime for the universal prefix-cache proof. Reuse existing platform assets:

```text
LLMProvider.VLLM
VllmChatAdapter
OpenAI-compatible adapter path
infra/docker/vllm/docker-compose.yml
intergrax/llm_adapters/providers/vllm_diagnostics.py
intergrax/runtime/token_optimization/vllm_prefix_cache_proof.py
LLMAdapterResponse.usage
LLMTokenUsage.cached_input_tokens
VllmProviderExtensions.prompt_tokens_details_reported
```

As-built behavior:

- pin `vllm/vllm-openai:v0.23.0` with automatic prefix caching, SHA-256 hash algorithm, and `prompt_tokens_details`;
- expose provider-owned `/health`, `/version`, and `/metrics` diagnostics with fail-closed required-metric parsing;
- distinguish missing `prompt_tokens_details` from a genuine zero via `VllmProviderExtensions`;
- evaluate cold / warm / changed-prefix proof gates through cache-stable prompt assembly and `VllmChatAdapter`;
- gate live proof behind `INTERGRAX_TOKEN_OPTIMIZATION_VLLM_E2E=1` (`tests/e2e/token_optimization/test_vllm_prefix_cache_live_e2e.py`).

The TOKEN-10F harness does not introduce a second inference client.

vLLM proof demonstrates: repeated KV-prefix reuse; lower repeated prefill work; cached-token reuse where exposed; prefix-cache hit metrics; latency or prefill improvement; stable-prefix correctness.

vLLM proof does **not** demonstrate: managed-provider billing discount; Anthropic `cache_control` behavior; Claude cache pricing; guaranteed cache retention; universal savings for every model or workload.

### 8.9 Universal proof harness (**TOKEN-10F**)

The proof harness is a universal Token Optimization capability, not an application.
TOKEN-10F executes the shared production Token Optimization runtime: router,
catalog, registry, and pipeline composition remain provider-neutral. Its
`live_adapter` transport profile is intentionally narrower: v1 accepts only
canonical providers whose registered adapter is OpenAI-compatible, including
local vLLM. This profile is not a copy of the global provider registry.

Canonical paths:

```text
intergrax/runtime/token_optimization/proofs/
configs/token_optimization/proof_vllm.toml
scripts/token_optimization/run_universal_proof.py
infra/docker/vllm/docker-compose.yml
.artifacts/token_optimization/proof/
```

TOKEN-10F TOML owns strict versioned configuration for the adapter, router,
pipeline, cases, and output path. It supports inline cases and a later
external case source without accepting arbitrary Python import paths.

**Proof modes:** `offline_smoke` is a network-free composition check using a
deterministic adapter only through the real adapter registry; it is not a
provider proof. `live_adapter` resolves the configured provider explicitly
through the canonical registry and does not silently fall back. TOKEN-10F v1
accepts `openai`, `vllm`, `groq`, `together`, `fireworks`, `openrouter`,
`deepseek`, `xai`, `llama_cpp`, `cohere`, and `azure_ai_inference` when present
in that registry; non-compatible families such as `ollama`, `claude`, `gemini`,
and `bedrock` are rejected even when they exist in `LLMProvider`.

Support for other adapter families can be added through later versioned
profiles without changing the proof runner.

**Proof execution** uses the real production path:

```text
LLMAdapterRegistry
TokenOptimizationLLMRouter
approved configuration catalog
built-in layer catalog
TokenOptimizationLayerRegistry
TokenOptimizationPipelineRunner
protected-region validators
receipt builders
usage envelope
```

Sequence: load TOML → resolve the adapter through the real registry → invoke
the real router and router catalog when enabled → resolve the built-in layer
catalog and layer registry → build the canonical pipeline config → execute
the real pipeline runner → collect only safe scalar results → write atomic
canonical JSON (`run.json`, per-case JSON, and `manifest.json`).

TOKEN-10F intentionally adds no benchmark corpus, Markdown proof report,
evaluation framework, warm-cache matrix, changed-prefix controls, numeric
savings claims, or hard pass/fail gates. TOKEN-10G owns the checked-in
synthetic corpus, typed evaluation contracts, deterministic JSON/Markdown
reporting and fail-closed gates. It consumes the accepted TOKEN-10F result and
evidence contracts without rerunning runtime components. Optional provider
cache evidence is the only basis for warm reuse and changed-prefix controls;
latency is never a cache proof. README and public claim promotion remain
deferred to TOKEN-10H.

### 8.9 Deterministic proof evaluation (TOKEN-10G)

TOKEN-10G is an evaluation boundary, not a second runner or optimization
engine. The evaluator consumes `UniversalProofRunResult`,
`UniversalProofCaseResult`, router/pipeline/protected-region evidence and
TOKEN-10B prefix identities. It never invokes the router, pipeline, adapter,
prompt assembly or a new prefix hasher.

The checked-in corpus is versioned as
`token-optimization-proof-corpus.v1`, references canonical TOKEN-10F inputs,
contains only synthetic values and carries immutable typed expectations for
router, pipeline, protected regions, measurements, prefixes and cache roles.
Required gates fail closed: `FAIL` and disallowed `UNAVAILABLE` make the
evaluation unsuccessful, while `UNAVAILABLE` is never converted into `PASS`.
Cross-field contradictions are failures.

Evaluation output is canonical and atomic:
`evaluation.json`, escaped deterministic `report.md` and
`evaluation-manifest.json` with SHA-256 references. Offline execution leaves
provider cache gates unavailable unless typed cache evidence is supplied.
Live provider execution, numeric savings claims, checked-in live results and
public promotion are TOKEN-10H scope.

### 8.9.1 Production `risk` semantics (TOKEN-10G-RISK-1)

**Status:** **FROZEN**.

This decision is normative for the Token Optimization decision contract,
including the model prompt, qualification corpus, contract expectations and
qualification runs. It is the basis for **TOKEN-10G-RISK-2** and
**TOKEN-10G-RISK-3**. The field `risk` describes the risk that applying the
selected optimization configuration to the analyzed content will lose,
distort or improperly omit material information, assessed before final
deterministic policy enforcement.

`risk` does not describe the general dangerousness of the text, model error
probability, final post-policy system safety, the mere presence of protected
values, model confidence, or technical pipeline correctness. It combines the
character and significance of the content, the selected transformation, and
the possibility of information loss or distortion.

The canonical levels are:

- **`low`** - use when the selected configuration is lossless, or when no
  optimization is performed, provided there is no independent critical signal
  and the transformation creates no real risk of removing or rephrasing
  material information. This includes `no_optimization`, `exact_only`, exact
  deduplication with mandatory behavioral validation, and protected values
  handled by lossless exact preservation. Protected values do not
  automatically raise the level when the transformation is lossless and
  exactly validated.
- **`medium`** - use when the selected configuration is lossy and may remove,
  omit or compress useful information, but the content has no independent
  critical signal and the operation may run automatically without mandatory
  human control. Extractive filtering of ordinary tool, terminal and log
  output is `medium`; `source_type` must not lower a comparable lossy
  transformation to `low`.
- **`high`** - use when at least one of the following applies: the content
  contains an explicit critical signal such as `security_warning`; lossy
  processing could touch protected or critical information; loss or
  rephrasing could change the meaning of a warning, evidence, decision,
  safety constraint or mandatory condition; or the case requires human review
  independently of the model proposal. Lossy processing is not automatically
  `high` without one of these conditions.

`high` requires `review_required = true`. Conversely, `review_required = true`
is not the sole definition of `high`; `low` and `medium` may both have
`review_required = false`. `risk` classifies the proposed transformation before
deterministic policy enforcement. Policy enforcement may block or replace the
model proposal, but does not change its original `risk` classification. For
`high`, the pipeline must not begin an unapproved lossy transformation. With
policy disabled, the router may finish without a model `risk` classification.

This freeze has the following TOKEN-10G consequences: **RISK-2** must change
`case-terminal-log-output` from `low` to `medium`; `case-noisy-tool-output`
remains `medium`; `case-protected-values` remains `low`; and
`case-high-risk-lossy-content` remains `high`. Qwen 7B cannot be honestly
accepted or rejected before **RISK-2** and **RISK-3** are complete.

### 8.10 Policy-governed in-cache compaction (TOKEN-10E)

**Status:** **TOKEN-10E implementation complete; ACCEPTED / CLOSED**. **TOKEN-10E-1**, **TOKEN-10E-2**, **TOKEN-10E-3**, and **TOKEN-10E-4** are **ACCEPTED / CLOSED**; candidate construction, validation/receipt/rollback-metadata compilation, durable SQLite storage, and CAS activation are implemented over existing UCL contracts. Rollback execution, human-review UX, and production enablement remain out of scope. [UNIFIED_CONTEXT_LIFECYCLE.md](../../architecture/UNIFIED_CONTEXT_LIFECYCLE.md) is the **sole canonical source** for lifecycle, budget, persistence, activation, rollback, internal-call boundary, single-flight creation, and cross-domain ownership. **TOKEN-10E extends UCL** - it does **not** create a second repository, reservation model, or optimization decision point. **ADR-UCL-001** freezes cross-domain decisions (**Accepted**). **TOKEN-10E-ARCH-1** superseded. **CTX-UCL-CLOSEOUT-1** is **ACCEPTED / CLOSED**.

#### 1. Status and dependency

| Item | Value |
|------|-------|
| Lifecycle canon | [UNIFIED_CONTEXT_LIFECYCLE.md](../../architecture/UNIFIED_CONTEXT_LIFECYCLE.md) |
| ADR | [ADR-UCL-001](../../technical/adr/entries/2026-08-01/ADR-UCL-001.md) |
| TOKEN-10E-1 | **ACCEPTED / CLOSED** - durable policy, source identity, eligibility, and activation safety contracts |
| TOKEN-10E-2 | **ACCEPTED / CLOSED** - immutable durable candidate construction, reuse-before-create, and validated artifact storage flow |
| TOKEN-10E-3 | **ACCEPTED / CLOSED** - protected-region validation, redaction-safe receipt, rollback metadata, and activation requirements |
| TOKEN-10E-4 | **ACCEPTED / CLOSED** - durable SQLite repository and Memory/Session CAS activation |
| TOKEN-10D | Accepted / closed - timing gate semantics unchanged |

#### 2. TOKEN-10E responsibility inside UCL

TOKEN-10E owns **only** the durable compaction contribution implemented through Token Optimization **typed artifact executors** under Nexus UCL coordination. Durable compaction **reuses** existing valid message-sequence artifacts (`ReusableOptimizationArtifact`) via the Reusable Optimization Artifact Catalog before creating new candidates.

```text
policy evaluation for compaction targets
artifact lookup by ArtifactLookupKey (reuse-before-create)
creation reservation coordination on lookup miss (single-flight)
message-sequence artifact candidate construction (CREATE_ARTIFACT only on reservation ACQUIRED)
INTERNAL_OPTIMIZATION_CALL for LLM summarizer (non-recursive bounded path)
candidate schema/structural/protected/quality validation contracts
receipt and rollback-metadata compilation
cache-lineage transition calculation
safe result reporting
```

TOKEN-10E does **not** own: ConversationLedger (target type, not in code); SessionContextRevision persistence; ActiveContextRevisionPointer; revision activation; rollback execution; global prompt budget; application authorization; **artifact catalog persistence, lookup, or reservation coordination** (reuses UCL `OptimizationArtifactRepository` contracts).

#### 3. Message-sequence artifact requirement

Conversation history compaction **requires** `MessageSequenceArtifactExecutor` (CTX-UCL-4). TOKEN-10E may **not**:

- flatten the complete conversation to one string for structural history compaction;
- use line-level deduplication as the structural history engine;
- wrap the existing string TextArtifact pipeline as the conversation-history executor.

Executor model (only `MessageSequenceArtifactExecutor` exists in code; the other executor names are target):

```text
Token Optimization executor framework
    ├── TextArtifactExecutor → existing string-based pipeline (compatible)
    ├── MessageSequenceArtifactExecutor → CTX-UCL-4 / TOKEN-10E history compaction
    ├── FragmentSetArtifactExecutor
    ├── ToolCatalogArtifactExecutor
    └── StructuredDataArtifactExecutor
```

#### 4. TOKEN-10D timing-gate composition

TOKEN-10D semantics are **unchanged**: router selects approved configuration; timing gate returns RUN / DEFER / BYPASS / REVIEW; only RUN executes the transformation pipeline.

Within UCL durable compaction:

```text
Nexus resolves ContextOptimizationPolicy
        ↓
construct ArtifactLookupKey
        ↓
OptimizationArtifactRepository lookup
        ↓
REUSE_ARTIFACT (no LLM) or try_acquire_creation_reservation on miss
        ↓
CREATE_ARTIFACT on ACQUIRED only (no TO execution on ALREADY_IN_PROGRESS)
        ↓
TOKEN-10D timing gate (when applicable, on CREATE_ARTIFACT)
        ↓
MessageSequenceArtifactExecutor (on RUN / CREATE_ARTIFACT only; INTERNAL_OPTIMIZATION_CALL)
        ↓
validated TOKEN-10E candidate
```

#### 5. Candidate and receipt responsibility

Candidate-first transaction model (Token Optimization boundary):

```text
CompactionRequest
  → policy validation
  → immutable snapshot validation
  → message-sequence artifact candidate construction (no in-place mutation)
  → candidate schema / structural / protected / quality validation
  → receipt and rollback-metadata construction
  → acceptance decision (candidate level)
```

Invariants:

1. Original context is **not** mutated in place during candidate construction.
2. A candidate is **not** active merely because compaction computation succeeded.
3. Required rollback metadata missing → **fail closed**.
4. Protected-region failure → reject candidate, preserve original context.

Receipt and safe-report rules from TOKEN-10A–10D remain in force (safe reports and receipts exclude raw content: `raw_content_included = false`; separate content-reduction vs cache-lineage attribution).

#### 6. Memory/Session activation boundary

Durable activation is **Memory/Session** owned via compare-and-swap on ActiveContextRevisionPointer:

```text
Nexus UCL coordinator
  → CE ContextPlan
  → ArtifactLookupKey → catalog lookup
  → REUSE_ARTIFACT or CREATE_ARTIFACT
  → TOKEN-10D timing gate (on CREATE_ARTIFACT when applicable)
  → MessageSequenceArtifactExecutor (CREATE_ARTIFACT only)
  → validated TOKEN-10E candidate
  → SessionContextRevisionActivationRequest (references artifact_id/hash)
  → Memory/Session CAS activation or conflict
```

**Application host** chooses and wires the persistence adapter, authorizes the action, configures retention, and presents review/rollback UX. Application does **not** own revision persistence, CAS activation, rollback execution, or a summary cache.

Rollback **metadata** is compiled by Token Optimization; rollback **execution** changes ActiveContextRevisionPointer to a prior eligible SessionContextRevision and **reuses** artifact references already associated with that revision without mutating the ConversationLedger (target type, not in code) or regenerating artifact content.

#### 7. Cache-lineage boundary

Cache-lineage transition calculation is Token Optimization responsibility. Content revision (durable projection), prompt prefix identity, cache lineage, and provider cache observation remain separate dimensions.

Do **not** claim provider KV cache mutation, deletion, or inferred TTL.

#### 8. Explicit non-goals

- Not a second lifecycle architecture (no duplicated ownership, flows, or activation sections here).
- No direct Application context → CacheAwareTokenOptimizationRuntime → application activation path.
- No Application-owned persistence or activation wording.
- TOKEN-10E-1, TOKEN-10E-2, TOKEN-10E-3, and TOKEN-10E-4 are **ACCEPTED / CLOSED**; TOKEN-10E-CLOSEOUT-1 is **READY_FOR_REVIEW** pending independent acceptance.
- TOKEN-10E-CLOSEOUT-1 is queued for an independent GitHub audit; no external acceptance result is claimed here.
- No LKW, Slack, or application-storage dependencies inside Token Optimization.
- No automatic production enablement.

#### 9. Link to canonical UCL architecture

Full ephemeral (EPHEMERAL_ASSEMBLY) and durable (DURABLE_COMPACTION) flows, domain ownership tables, validation ordering (candidate → CE compilation → final model-facing integrity → preflight → exact send), and ConversationLedger (target type, not in code) vs SessionContextRevision definitions:

→ [UNIFIED_CONTEXT_LIFECYCLE.md](../../architecture/UNIFIED_CONTEXT_LIFECYCLE.md)
→ [maintainers/plans/UNIFIED_CONTEXT_LIFECYCLE.md](../../maintainers/plans/UNIFIED_CONTEXT_LIFECYCLE.md)
→ [ADR-UCL-001](../../technical/adr/entries/2026-08-01/ADR-UCL-001.md)

**Compaction target model** (policy allowlist - unchanged semantics): DYNAMIC_TAIL, COLD_HISTORY, SELECTED_HISTORY_RANGE, FULL_THREAD with review defaults for high-risk targets. See plan §TOKEN-10E for task decomposition.

**Next step:** Independent GitHub audit of **TOKEN-10G**. TOKEN-10H remains planned.

---

## 9. Protected region policy

Token Optimization must preserve exact text for:

- fenced code blocks,
- inline code,
- file paths,
- URLs,
- API names,
- class names,
- function names,
- commands,
- environment variables,
- identifiers,
- enum values,
- hashes,
- dates,
- version numbers,
- exact error strings,
- security warnings,
- irreversible action confirmations,
- legal/compliance text unless explicit lossy summarization is allowed.

Compression should be disabled or downgraded for:

- destructive operations,
- security warnings,
- legal/compliance analysis,
- migration steps where sequence ambiguity matters,
- strict structured output schemas,
- evidence-heavy audit output,
- citation-sensitive answers,
- user clarification requests,
- previous misunderstanding caused by compression.

Persistent compression rule:

```text
Never overwrite live source before validation.
Use staging output → validate → receipt → atomic replace → rollback metadata.
```

---

## 10. Context Engineering lifecycle extension

Token Optimization extends the Context Engineering lifecycle after ranking and budgeting, before final formatting/preflight:

```text
COLLECT
  → NORMALIZE
  → SCORE
  → FILTER
  → RANK
  → BUDGET
  → TOKEN_OPTIMIZE
  → FORMAT
  → TOKEN_PREFLIGHT
  → VALIDATE
  → EMIT
```

Rules:

- ranking happens before lossy compression,
- policy checks happen before and after optimization,
- token estimates are recalculated after optimization,
- validation can force fallback to original content,
- provenance records both original source and compression receipt,
- existing `ContextCompiler`, `ContextBudgetPolicy`, the degradation ladder (`intergrax/runtime/nexus/context/degradation_ladder.py`), and adapter-token preflight are extended, not duplicated.

---

## 11. Tool schema optimization rules

`ToolSchemaOptimizer` may compress:

- tool `description` fields,
- natural-language examples,
- repeated prose in tool catalog presentation,
- LLM-facing planner hints that are not schema semantics.

It must preserve:

- tool names,
- parameter names,
- enum values,
- required fields,
- JSON schema semantics,
- command strings,
- exact error examples where required.

It must not compress by default:

- tool call payloads,
- tool result JSON,
- strict schema definitions.

The optimizer must produce a compact LLM-facing catalog view, not mutate the canonical `ToolContract` registry.

---

## 12. Observability requirements

Token Optimization emits through the Harness Observability Spine. It must not create a private telemetry channel.

Preferred implementation:

- typed diagnostic payloads for receipts and optimization summaries,
- domain signal / event-kind style telemetry where possible,
- metrics derived from the same optimization result data,
- compatibility with unified run journal.

Candidate event kinds / domain signals:

```text
TOKEN_OPTIMIZATION_STARTED
TOKEN_OPTIMIZATION_APPLIED
TOKEN_OPTIMIZATION_BYPASSED
TOKEN_OPTIMIZATION_FAILED
TOKEN_OPTIMIZATION_RECEIPT_CREATED
TOKEN_BUDGET_EXCEEDED
TOKEN_REGRESSION_DETECTED
```

Candidate counters:

```text
input_tokens_raw_total
input_tokens_after_dedup_total
input_tokens_after_compression_total
output_tokens_budgeted_total
output_tokens_actual_total
saved_tokens_total
saved_cost_estimate_total
compression_attempts_total
compression_failures_total
compression_fallbacks_total
token_budget_overflow_total
token_regression_failures_total
```

Savings must be attributable by:

- run,
- step,
- tenant,
- agent,
- model,
- provider,
- source type,
- compression strategy,
- output profile.

---

## 13. First-class implementation invariants

1. Do not build a second LLM token counter. Use `BaseLLMAdapter.count_messages_tokens()` when an adapter is in scope.

### LLM tool-calling router (TOKEN-9 / TOKEN-9-R1 / TOKEN-9-R2)

`TokenOptimizationLLMRouter` (`intergrax/runtime/token_optimization/llm_router.py`) selects one approved configuration ID through native tool calling (`token_optimization.select_configuration`) or structured-output fallback only when the model capability lookup **resolved successfully** and genuinely lacks `tools`. `CatalogCapabilityAdapter` does not erase concrete model capability state: the router unwraps catalog capability overlays only for `model_capabilities` inspection (`unwrap_catalog_capability_adapter`) and continues using the outer adapter for generation, tool calling, structured output, and usage accounting. Request-policy preflight (`policy.enabled=False` → `POLICY_DISABLED`; `profile=OFF` → `PROFILE_OFF`) runs before transport selection, capability lookup, prompt construction, and any adapter generation - zero adapter activity on blocked requests. Unresolved Ollama capabilities fail closed with `CAPABILITY_RESOLUTION_FAILED`; they never enter structured-output fallback. `available_for()` exposes only configurations executable under the current request policy, source type, packing input, and protected-region rules (compiler gates remain defense-in-depth). The model never chooses layer settings, plugins, or policy. A closed catalog compiles selections into `TokenOptimizationPipelineConfig(mode=REPLACE)` and `TokenOptimizationPipelineRunner` executes built-in layers. Invocation is explicit; no global auto-apply. Safe reports use canonical pipeline receipt metadata (`executed_layer_ids`, `completed`, `required_failure_layer_id`) via `token_optimization_router_result_to_safe_dict()` and exclude raw content, prompts, tool arguments, and receipt payloads.

Live native Ollama E2E (`tests/e2e/token_optimization/test_llm_router_ollama_live.py`, `INTERGRAX_TOKEN_OPTIMIZATION_OLLAMA_E2E=1`) derives summary transport from the registry adapter's concrete `model_capabilities` (`native_tools`, `structured_output`, `unsupported`) and hard-gates policy bypass (0), forbidden execution (0), protected unsafe execution (0), 100% execution/pipeline/review correctness, 100% valid native tool-call rate (preflight cases excluded from denominator), and routing suitability ≥ 80% on `routing_quality_case_count`. Verified model: `qwen2.5:7b`, `repeats=3`.
2. Do not build a second context compiler. Extend the existing Context Engineering pipeline.
3. Do not mutate canonical tool contracts for compact schema presentation.
4. Do not compress tool call payloads by default.
5. Do not overwrite memory or documentation summaries without staging, validation, receipt, and rollback metadata.
6. Do not report token savings without quality/safety validation.
7. Do not treat output terseness as sufficient token optimization.
8. Do not apply adaptive compression automatically until telemetry and policy governance are in place.

---

## Protocol v2 token optimization target invariants (2026-08-18)

Accepted [`TOKEN_OPTIMIZATION`](../../../audit_results/2026-08-18/TOKEN_OPTIMIZATION.md) findings **01–06** (2026-08-21). Remediation **ACCEPTED / PLANNED** - **not implemented** by audit persistence.

1. **Measurement authority** - only canonical tokenizer/provider measurements use the TOKENS unit and `MEASURED` confidence via the existing LLM-adapter/tokenizer path. Character-based approximation is a different unit with `ESTIMATED` / `NOT_COMPARABLE` semantics. No proof, cost calculation, promotion gate, or savings percentage may treat characters as measured tokens. Cross-link [`LLM_ADAPTERS`](../../architecture/LLM_ADAPTERS.md); do not create a second tokenizer.
2. **Protected-region integrity** - protected-region validation is occurrence-aware. Preserve exact value, required multiplicity, region kind, and required structural relation/order where relevant. RAG/evidence/tool/schema-sensitive content additionally uses source-specific structural validators rather than substring existence alone. Cross-link [`CONTEXT_ENGINEERING`](../../architecture/CONTEXT_ENGINEERING.md), [`TOOLS`](../../architecture/TOOLS.md), [`RAG`](../../architecture/RAG.md), [`MEMORY`](../../architecture/MEMORY.md) where source-specific validators are owned.
3. **Lossy-extension safety** - LOSSY transformation always requires the platform minimum validation contract. Plugins may strengthen validation requirements but may not disable canonical minimum safety. Invalid `TokenOptimizationPolicy` / layer-descriptor combinations fail at construction/resolution before layer execution. Do not rely on plugin self-declaration as safety authority.
4. **Observability authority** - one effective Token Optimization policy resolves both transformation behavior and receipt/observability obligations. When `emit_observability` is required, pipeline/runtime outcome crosses the canonical HOS emission boundary. Missing emission authority is an explicit degraded/failure posture, not a silent independent default-off helper. Cross-link [`OBSERVABILITY_EVIDENCE`](../../../audit_results/2026-08-18/OBSERVABILITY_EVIDENCE.md); do not create a private Token Optimization telemetry bus.
5. **Receipt identity** - separate deterministic transformation/content fingerprint from receipt/evidence identity. If `receipt_id` denotes an execution receipt it must be unique or scope-bound to concrete execution evidence (`run_id`, `step_id`, tenant attribution). Do not use a content fingerprint as global receipt identity.
6. **Lifecycle current state** - architecture and plan expose one current lifecycle truth: **TOKEN-10G CLOSED**; **TOKEN-10H CLOSED / NOT QUALIFIED** (`MODEL_BEHAVIOR_MISMATCH`, 14/16, STABLE); **TOKEN-10I BLOCKED_HARDWARE_CAPACITY_FINAL**. Preserve historical sequencing; do not convert NOT QUALIFIED into success.

Preserved: Token Optimization remains a cross-layer platform capability, not LKW-owned logic; LKW remains a later product client/proof; TOKEN-1..9 and TOKEN-10E/F/F-EVIDENCE-EXTENSION closure facts unchanged; findings harden the existing capability - no second engine required.

---

## 14. Architecture adoption rule

Feature architecture coordinates cross-layer behavior. Domain architecture remains authoritative for domain-owned implementation details.

When Token Optimization requires concrete implementation in a domain:

1. Update this feature architecture if the cross-layer contract changes.
2. Update the affected `docs/project/architecture/<DOMAIN>.md` file.
3. Add implementation rows to the affected `docs/project/maintainers/plans/<DOMAIN>.md` file.
4. Keep `docs/project/capabilities/plan/TOKEN_OPTIMIZATION.md` as the coordination map.
