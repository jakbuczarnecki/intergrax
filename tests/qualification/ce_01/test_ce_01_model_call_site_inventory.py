# © Artur Czarnecki. All rights reserved.

"""CE-01 model call-site inventory (INV-17 evidence, facts only).

The gate enumerates, by AST, every attribute use of an ``LLMAdapter``
model-invoking method in non-test production modules under ``intergrax/``,
``agents/`` and ``applications/`` (``intergrax/llm_adapters`` excluded) and
compares the result for exact equality with ``EXPECTED_INVENTORY``. A new,
moved, renamed or removed call site turns the gate red and is named in the
failure message.

The gate records facts. Whether a ``NOT_CE_ASSEMBLED`` site is in or out of
the scope of INV-17 ("every canonical model call crosses Context Engineering")
is not decided here; that ruling is made elsewhere and is not implied by any
classification below.

Classes:

- ``CE_ASSEMBLED``: messages come from ``ContextEngine.assemble``.
- ``TRANSPORT_WRAPPER``: forwards messages it was given; assembly happens in
  the caller (the static chain is asserted where possible).
- ``INPUT_ORIGIN_NOT_DETERMINED``: accepts caller messages or builds some of
  its own; the origin of caller input is not determined statically.
- ``NOT_CE_ASSEMBLED``: builds its own prompt or messages in a production
  module; no ``ContextEngine.assemble`` in its path.
- ``NON_PRODUCTION``: benchmark, proof, qualification job or legacy module.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCAN_ROOTS = ("intergrax", "agents", "applications")
EXCLUDED_PREFIXES = ("intergrax/llm_adapters/",)

# Derived from intergrax/llm_adapters/contracts/llm_adapter.py (LLMAdapter):
# the only model-invoking methods of the protocol.
MODEL_METHODS = frozenset(
    {
        "generate_messages",
        "generate_structured",
        "generate_with_tools",
        "stream_messages",
        "stream_with_tools",
    }
)

CE_ASSEMBLED = "CE_ASSEMBLED"
TRANSPORT_WRAPPER = "TRANSPORT_WRAPPER"
UNDETERMINED = "INPUT_ORIGIN_NOT_DETERMINED"
NOT_CE = "NOT_CE_ASSEMBLED"
NON_PROD = "NON_PRODUCTION"
CLASSES = frozenset({CE_ASSEMBLED, TRANSPORT_WRAPPER, UNDETERMINED, NOT_CE, NON_PROD})

_LW = "applications/local_workspace_application"
_MR = "intergrax/runtime"
_EV = f"{_MR}/llm/model_call_runtime_evidence_adapter.py"
_VLLM = f"{_MR}/token_optimization/proofs/vllm_prefix_cache_live.py"
_SUP = "intergrax/supervisor/supervisor.py"
_WS = "intergrax/websearch/service"

# key: (module, enclosing qualified function, method, number of calls)
EXPECTED_INVENTORY: dict[tuple[str, str, str, int], tuple[str, str]] = {
    # --- qualification jobs (agents/*_qualifier) ---
    ("agents/model_routing_qualifier/steps/model_routing_job.py", "run_model_routing_job", "generate_messages", 1): (
        NON_PROD,
        "qualification job; builds system+user messages from its own prompt",
    ),
    (
        "agents/tool_selection_qualifier/steps/tool_selection_job.py",
        "_answer_from_tool_result",
        "generate_messages",
        1,
    ): (NON_PROD, "qualification job; own bias/factual prompt"),
    (
        "agents/tool_selection_qualifier/steps/tool_selection_job.py",
        "_decide_tool_with_llm",
        "generate_with_tools",
        1,
    ): (NON_PROD, "qualification job; own system/task messages"),
    (
        "agents/web_search_qualifier/source_selection/llm_selector.py",
        "LLMSourceSelector.select",
        "generate_messages",
        1,
    ): (NON_PROD, "web-search qualifier source selector; own system prompt"),
    ("agents/web_search_qualifier/steps/web_search_job.py", "_llm_text", "generate_messages", 1): (
        NON_PROD,
        "qualification job; own system/user text",
    ),
    # --- applications ---
    (f"{_LW}/benchmarks/local_model_qualification/protocols.py", "run_protocol_attempt", "generate_structured", 1): (
        NON_PROD,
        "benchmark protocol runner; messages from build_protocol_messages",
    ),
    (f"{_LW}/benchmarks/local_model_qualification/protocols.py", "run_protocol_attempt", "generate_with_tools", 1): (
        NON_PROD,
        "benchmark protocol runner; messages from build_protocol_messages",
    ),
    (f"{_LW}/model_runtime_proof/stages.py", "run_basic_generation", "generate_messages", 1): (
        NON_PROD,
        "model runtime proof stage; single user prompt",
    ),
    (f"{_LW}/model_runtime_proof/stages.py", "run_tool_call_and_execution", "generate_with_tools", 1): (
        NON_PROD,
        "model runtime proof stage; single user prompt",
    ),
    (f"{_LW}/workspaces/ask_answer_assembler.py", "AskAnswerAssembler.assemble", "generate_messages", 1): (
        NOT_CE,
        "builds system prompt plus question/evidence messages itself",
    ),
    (
        f"{_LW}/workspaces/hybrid_ask_answer_assembler.py",
        "HybridAskAnswerAssemblerV2.assemble",
        "generate_messages",
        1,
    ): (NOT_CE, "builds system prompt plus question/evidence messages itself"),
    (
        f"{_LW}/conversation/interaction_planner.py",
        "ConversationInteractionPlanner._generate_draft",
        "generate_structured",
        1,
    ): (NOT_CE, "adapter method passed to asyncio.to_thread; messages from build_planning_messages"),
    # --- intergrax: authoring / codecraft / legacy / memory ---
    ("intergrax/agents/authoring/llm_router.py", "LLMAdapterCompletePort.complete._call", "generate_messages", 1): (
        NOT_CE,
        "wraps a plain prompt string into one user message; no assembly in this path",
    ),
    (
        "intergrax/agents/authoring/llm_router.py",
        "LLMAdapterCompletePort.complete_messages._call",
        "generate_messages",
        1,
    ): (
        TRANSPORT_WRAPPER,
        "forwards given messages; graph assembly reaches it via model_input_messages metadata (chain asserted)",
    ),
    ("intergrax/codecraft/llm_codegen_adapter.py", "LLMCodeGenerationAdapter.generate", "generate_messages", 1): (
        NOT_CE,
        "builds codegen messages itself",
    ),
    ("intergrax/codecraft/llm_codegen_adapter.py", "LLMCodeGenerationAdapter.patch", "generate_messages", 1): (
        NOT_CE,
        "builds patch messages itself",
    ),
    ("intergrax/legacy/rag_answers/pipeline/answer_pipeline.py", "AnswerPipeline.run", "generate_messages", 1): (
        NON_PROD,
        "legacy RAG answer pipeline; builds its own messages",
    ),
    (
        "intergrax/memory/strategies/defaults/llm_extraction.py",
        "LlmMemoryExtractionStrategy._call_llm",
        "generate_messages",
        1,
    ): (NOT_CE, "builds memory-extraction messages itself"),
    # --- intergrax: rag ---
    ("intergrax/rag/contextual/chunk_enricher.py", "ContextualChunkEnricher._situate", "generate_messages", 1): (
        NOT_CE,
        "single user message from own prompt",
    ),
    (
        "intergrax/rag/graph/indexer/community_report_graph_indexer.py",
        "CommunityReportGraphIndexer._summarize",
        "generate_messages",
        1,
    ): (NOT_CE, "single user message from own prompt"),
    ("intergrax/rag/graph/indexer/llm_graph_indexer.py", "LlmGraphIndexer._index_one", "generate_messages", 1): (
        NOT_CE,
        "single user message from own prompt",
    ),
    ("intergrax/rag/query/query_expander.py", "LlmQueryExpander.expand", "generate_messages", 1): (
        NOT_CE,
        "single user message from own prompt",
    ),
    ("intergrax/rag/retrieval/query_refiner.py", "LlmQueryRefiner.refine", "generate_messages", 1): (
        NOT_CE,
        "single user message from own prompt",
    ),
    ("intergrax/rag/routing/llm_tier_classifier.py", "classify_route_tier_with_llm", "generate_messages", 1): (
        NOT_CE,
        "single user message from own prompt",
    ),
    # --- intergrax: runtime ---
    (f"{_MR}/execution/inference.py", "InferenceExecutor.execute._invoke", "generate_structured", 1): (
        NOT_CE,
        "uses request.input as given by the caller; no ContextEngine.assemble in this module",
    ),
    (f"{_EV}", "ModelCallRuntimeEvidenceAdapter.generate_messages", "generate_messages", 1): (
        TRANSPORT_WRAPPER,
        "evidence decorator; forwards the call unchanged",
    ),
    (f"{_EV}", "ModelCallRuntimeEvidenceAdapter.generate_structured", "generate_structured", 1): (
        TRANSPORT_WRAPPER,
        "evidence decorator; forwards the call unchanged",
    ),
    (f"{_EV}", "ModelCallRuntimeEvidenceAdapter.generate_with_tools", "generate_with_tools", 1): (
        TRANSPORT_WRAPPER,
        "evidence decorator; forwards the call unchanged",
    ),
    (f"{_EV}", "ModelCallRuntimeEvidenceAdapter.stream_messages", "stream_messages", 1): (
        TRANSPORT_WRAPPER,
        "evidence decorator; forwards the call unchanged",
    ),
    (f"{_EV}", "ModelCallRuntimeEvidenceAdapter.stream_with_tools", "stream_with_tools", 1): (
        TRANSPORT_WRAPPER,
        "evidence decorator; forwards the call unchanged",
    ),
    (f"{_MR}/nexus/llm_task_classifier.py", "LlmTaskClassifier._infer_capability", "generate_messages", 1): (
        NOT_CE,
        "single user message from own classification prompt",
    ),
    (f"{_MR}/nexus/planning/nexus_plan_bridge.py", "build_nexus_plan_unified", "generate_messages", 1): (
        NOT_CE,
        "single user message from own planning prompt",
    ),
    (
        f"{_MR}/nexus/tools/tool_planning_service.py",
        "ToolPlanningService.plan_native_round",
        "generate_with_tools",
        1,
    ): (
        UNDETERMINED,
        "forwards messages from plan_tools; their origin depends on the caller and is not determined statically",
    ),
    (f"{_MR}/nexus/tools/tool_planning_service.py", "ToolPlanningService.plan_tools", "generate_messages", 1): (
        UNDETERMINED,
        "accepts a caller message list or builds system+user messages from a string; caller origin not determined",
    ),
    (
        f"{_MR}/organization/organization_profile_instructions_service.py",
        "OrganizationProfileInstructionsService._call_llm",
        "generate_messages",
        1,
    ): (NOT_CE, "builds profile-instruction messages itself"),
    (
        f"{_MR}/token_optimization/llm_router.py",
        "TokenOptimizationLLMRouter._obtain_decision_structured",
        "generate_structured",
        1,
    ): (NOT_CE, "messages built from router facts and own system prompt"),
    (_VLLM, "_execute_case", "generate_messages", 1): (NON_PROD, "live vLLM prefix-cache proof"),
    (_VLLM, "_execute_case", "generate_with_tools", 1): (NON_PROD, "live vLLM prefix-cache proof"),
    (_VLLM, "_execute_warmup", "generate_messages", 1): (NON_PROD, "live vLLM prefix-cache proof"),
    (_VLLM, "_execute_warmup", "generate_with_tools", 1): (NON_PROD, "live vLLM prefix-cache proof"),
    (
        f"{_MR}/user_profile/user_profile_instructions_service.py",
        "UserProfileInstructionsService._call_llm",
        "generate_messages",
        1,
    ): (NOT_CE, "builds profile-instruction messages itself"),
    # --- intergrax: supervisor / tools / websearch ---
    (_SUP, "IntergraxSupervisor._assign_step_with_llm", "generate_messages", 2): (
        NOT_CE,
        "builds assignment prompt messages itself",
    ),
    (_SUP, "IntergraxSupervisor._llm_decompose", "generate_messages", 3): (
        NOT_CE,
        "builds decomposition prompt messages itself",
    ),
    (_SUP, "IntergraxSupervisor._llm_plan_one_shot", "generate_messages", 2): (
        NOT_CE,
        "builds planning prompt messages itself",
    ),
    ("intergrax/tools/providers/eval/judge.py", "eval_judge", "generate_structured", 1): (
        NOT_CE,
        "messages from build_eval_judge_messages_from_input",
    ),
    (f"{_WS}/websearch_answerer.py", "WebSearchAnswerer.answer_async", "generate_messages", 1): (
        NOT_CE,
        "messages from WebSearchContextBuilder.build_messages_from_results",
    ),
    (f"{_WS}/websearch_context_generator.py", "MapReduceContextGenerator.generate", "generate_messages", 2): (
        NOT_CE,
        "builds map and reduce system/user messages itself",
    ),
}

# Static chains asserted for TRANSPORT_WRAPPER sites that receive CE output
# through a data hand-off. (module, called name that must appear in that module)
CE_CHAIN_LINKS: tuple[tuple[str, str], ...] = (
    ("intergrax/runtime/nexus/context/context_manager.py", "assemble"),
    ("intergrax/runtime/nexus/context/context_manager.py", "build_model_input_messages_envelope"),
    ("intergrax/agents/authoring/acp_run.py", "model_input_messages_from_metadata"),
)


def _is_excluded(rel: str) -> bool:
    parts = rel.split("/")
    return (
        rel.startswith(EXCLUDED_PREFIXES)
        or "tests" in parts
        or "test" in parts
        or parts[-1].startswith("test_")
        or parts[-1] == "conftest.py"
    )


class _Visitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.hits: Counter[tuple[str, str]] = Counter()

    def _scoped(self, node: ast.AST, name: str) -> None:
        self.stack.append(name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scoped(node, node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scoped(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scoped(node, node.name)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in MODEL_METHODS:
            self.hits[(".".join(self.stack) or "<module>", node.attr)] += 1
        self.generic_visit(node)


def scan_call_sites() -> Counter[tuple[str, str, str]]:
    found: Counter[tuple[str, str, str]] = Counter()
    for root in SCAN_ROOTS:
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if _is_excluded(rel):
                continue
            visitor = _Visitor()
            visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=rel))
            for (func, method), count in visitor.hits.items():
                found[(rel, func, method)] += count
    return found


def _called_names(rel: str) -> set[str]:
    tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                names.add(func.attr)
            elif isinstance(func, ast.Name):
                names.add(func.id)
    return names


def test_inventory_classes_are_known() -> None:
    for key, (klass, reason) in EXPECTED_INVENTORY.items():
        assert klass in CLASSES, f"unknown class {klass!r} for {key}"
        assert reason.strip(), f"empty reason for {key}"


def test_model_methods_match_adapter_contract() -> None:
    tree = ast.parse((REPO_ROOT / "intergrax/llm_adapters/contracts/llm_adapter.py").read_text(encoding="utf-8"))
    protocol = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "LLMAdapter")
    methods = {n.name for n in protocol.body if isinstance(n, ast.FunctionDef)}
    invoking = {m for m in methods if m.startswith(("generate_", "stream_"))}
    assert invoking == set(MODEL_METHODS), (
        f"LLMAdapter model-invoking methods changed: contract={sorted(invoking)} gate={sorted(MODEL_METHODS)}"
    )


def test_model_call_site_inventory_is_exact() -> None:
    found = {(m, f, meth): c for (m, f, meth), c in scan_call_sites().items()}
    expected = {(m, f, meth): c for (m, f, meth, c) in EXPECTED_INVENTORY}

    problems: list[str] = []
    for key in sorted(found.keys() - expected.keys()):
        problems.append(f"NEW call site not in inventory: {key[0]} :: {key[1]} -> {key[2]} x{found[key]}")
    for key in sorted(expected.keys() - found.keys()):
        problems.append(f"MISSING call site (moved, removed or renamed): {key[0]} :: {key[1]} -> {key[2]}")
    for key in sorted(found.keys() & expected.keys()):
        if found[key] != expected[key]:
            problems.append(
                f"COUNT changed: {key[0]} :: {key[1]} -> {key[2]} expected x{expected[key]} found x{found[key]}"
            )
    assert not problems, "model call-site inventory drift:\n" + "\n".join(problems)


def test_transport_wrapper_chain_reaches_context_assembly() -> None:
    """The authoring sink's input is produced by ContextEngine.assemble (static chain).

    Static limit: this asserts that the producing module calls ``assemble`` and
    builds the model-input envelope, and that the consuming module reads it from
    metadata. It does not prove that every runtime path takes this chain.
    """
    missing = [f"{module} does not call {name}" for module, name in CE_CHAIN_LINKS if name not in _called_names(module)]
    assert not missing, "; ".join(missing)


def test_ce_assembled_sites_reach_named_assembly() -> None:
    """CE_ASSEMBLED sites (currently none) must call an assemble function in their module."""
    for (module, func, _method, _count), (klass, _reason) in EXPECTED_INVENTORY.items():
        if klass == CE_ASSEMBLED:
            assert "assemble" in _called_names(module), f"{module} :: {func} does not reach assemble"
