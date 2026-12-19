# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import (
    build_adapter_response,
    final_stream_event,
    partial_stream_event,
)
from intergrax.llm_adapters._shared.stream_finish_signal import (
    StreamFinishSignal,
    finish_reason_from_raw,
    langchain_done_reason,
)
from intergrax.llm_adapters._shared.strict_tool_enforcement import (
    enforce_strict_tool_call_conformance,
    resolve_canonical_tool_definitions,
    wire_schemas_from_definitions,
)
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.image_captioning import ImageCaption
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider
from intergrax.llm_adapters.contracts.native_tool_choice import (
    NativeForcedFunctionChoice,
    NativeToolChoice,
)
from intergrax.llm_adapters.contracts.provider_extensions import LLMProviderExtensions
from intergrax.llm_adapters.contracts.stream_event import LLMStreamEvent
from intergrax.llm_adapters.contracts.strict_tool_arguments import (
    CanonicalFunctionToolDefinition,
)
from intergrax.llm_adapters.contracts.structured_result import LLMStructuredResult, TStructured
from intergrax.llm_adapters.contracts.token_usage import LLMTokenUsage
from intergrax.llm_adapters.contracts.tool_call import LLMToolCall
from intergrax.llm_adapters.governance.quota import LLMQuotaExceeded
from intergrax.llm_adapters.providers._langchain_compat import (
    tool_calls_from_langchain_message,
)
from intergrax.llm_adapters.providers._ollama_schema import prepare_ollama_generation_schema
from intergrax.llm_adapters.providers._ollama_tool_choice_projection import (
    project_ollama_native_tool_choice,
)
from intergrax.llm_adapters.providers._per_call_client import (
    CallClient,
    call_on_client,
    stream_on_client,
)
from intergrax.llm_adapters.providers.ollama_capabilities import (
    OllamaModelCapabilities,
    OllamaModelCapabilityResolver,
)
from intergrax.llm_adapters.registry.context_window import (
    init_adapter_context_window_tokens,
    resolve_context_window_tokens,
)
from intergrax.runtime.execution.deadline_provider_guard import ExecutionProtectedWorkDeniedError
from intergrax.utils import attribute_access


def _load_chat_ollama() -> Any:
    try:
        from langchain_ollama import ChatOllama
    except ModuleNotFoundError as exc:
        if exc.name != "langchain_ollama":
            raise
        raise RuntimeError(
            "LangChainOllamaAdapter requires the optional extra "
            "'llm-langchain-ollama'. Install it with "
            "'uv sync --extra llm-langchain-ollama'."
        ) from exc
    return ChatOllama


class LangChainOllamaAdapter(BaseLLMAdapter):
    """
    Adapter for Ollama models used via LangChain's ChatOllama interface.

    Native non-streaming tool calling is supported through ``ChatOllama.bind_tools()``.
    Structured output remains supported separately via ``with_structured_output()``.
    Tool streaming is not implemented. Model-level tool capability may vary by model.
    """

    # Conservative context window estimates for common Ollama models.
    # Extend this mapping with the models you actually use.
    _OLLAMA_CONTEXT_WINDOWS: dict[str, int] = {
        # LLaMA 3 / LLaMA 3.1
        "llama3:8b": 8_192,
        "llama3:70b": 8_192,
        "llama3.1:8b": 16_384,
        "llama3.1:70b": 16_384,
        # Qwen 2 / Qwen 2.5
        "qwen2:7b": 32_768,
        "qwen2:72b": 32_768,
        "qwen2.5:1.5b": 32_768,
        "qwen2.5:7b": 32_768,
        "qwen2.5:14b": 32_768,
        # Phi-3 / Phi-3.5
        "phi3:mini": 4_096,
        "phi3:medium": 8_192,
        "phi3.5:mini": 128_000,
        "phi3.5:moe": 128_000,
        # Mistral / Mixtral
        "mistral:7b": 8_192,
        "mixtral:8x7b": 32_768,
        # StarCoder2
        "starcoder2:7b": 8_192,
        "starcoder2:15b": 8_192,
        # Gemma 2
        "gemma2:2b": 8_192,
        "gemma2:9b": 8_192,
        "gemma2:27b": 8_192,
        # openAI
        "gpt-oss:20b": 128_000,
        "gpt-oss:120b": 128_000,
    }

    DEFAULT_MODEL = "llama3.1:latest"

    def _estimate_ollama_context_window_from_model(self, model: str) -> int:
        """
        Best-effort context window estimation for an Ollama model based on
        its name. This is computed once in the adapter __init__.
        """
        # Same single resolution path as ``__init__``: ModelCatalog first, the local table is
        # only a catalog-resolved fallback.
        return resolve_context_window_tokens(
            LLMProvider.OLLAMA,
            (model or "").strip(),
            legacy_windows=self._OLLAMA_CONTEXT_WINDOWS,
        )

    def __init__(
        self,
        chat: Any | None = None,
        model: str | None = None,
        context_window_tokens: int | None = None,
        *,
        capability_resolver: OllamaModelCapabilityResolver | None = None,
        base_url: str | None = None,
        **defaults,
    ):
        super().__init__()
        self._apply_defaults_call_config(defaults)

        resolved_model = model or self.DEFAULT_MODEL
        chat_kwargs: dict[str, Any] = {"model": resolved_model}
        if base_url is not None:
            chat_kwargs["base_url"] = base_url
        chat_type = _load_chat_ollama()
        # ``ChatOllama`` passes ``client_kwargs`` (the HTTP timeout) to the client it builds at construction,
        # so a call that carries an effective timeout runs on a ``ChatOllama`` built for that call, whose HTTP
        # client is closed after it (EX-D3-01). An injected ``chat`` cannot be rebuilt (fail closed).
        self.chat = chat if chat is not None else chat_type(**chat_kwargs)
        self._chat_factory: Callable[[float], CallClient[Any]] | None = None
        if chat is None:

            def _chat_with_timeout(timeout: float) -> CallClient[Any]:
                built = chat_type(**chat_kwargs, client_kwargs={"timeout": timeout})
                return CallClient(client=built, release=built._client._client.close)

            self._chat_factory = _chat_with_timeout
        self.defaults = defaults
        self._base_url = base_url
        self._capability_resolver = capability_resolver or OllamaModelCapabilityResolver(
            base_url=base_url,
        )
        self._model_capabilities: OllamaModelCapabilities | None = None

        if context_window_tokens is not None and int(context_window_tokens) > 0:
            defaults["context_window_tokens"] = int(context_window_tokens)

        self._context_window_tokens = int(
            init_adapter_context_window_tokens(
                provider=LLMProvider.OLLAMA,
                model=resolved_model,
                constructor_kwargs=defaults,
                legacy_windows=self._OLLAMA_CONTEXT_WINDOWS,
            )
        )

        self.provider = LLMProvider.OLLAMA
        self.model = self.chat.model

    def describe_image(self, image_path: str) -> ImageCaption:
        from intergrax.llm_adapters.providers.ollama_vision import describe_with_ollama

        return describe_with_ollama(image_path=image_path, model=self.model)

    @property
    def context_window_tokens(self) -> int:
        """
        Cached maximum context window (input + output tokens) for the
        configured Ollama model. Computed once in __init__.
        """
        return self._context_window_tokens

    # --------------------------------------------------------
    # Internal helpers
    # --------------------------------------------------------

    @staticmethod
    def _internal_tool_call_to_langchain(tool_call: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(tool_call, dict):
            raise ValueError("tool call must be a dictionary")

        if "name" in tool_call and "args" in tool_call:
            name = tool_call.get("name")
            if not name or not str(name).strip():
                raise ValueError("tool call requires name")
            args = tool_call.get("args")
            if not isinstance(args, dict):
                raise ValueError("tool call args must be a dictionary")
            return {
                "name": str(name),
                "args": args,
                "id": str(tool_call.get("id") or ""),
                "type": "tool_call",
            }

        fn = tool_call.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            if not name or not str(name).strip():
                raise ValueError("tool call requires name")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args or "{}")
                except json.JSONDecodeError:
                    raise ValueError("tool call arguments must be valid JSON") from None
                if not isinstance(parsed, dict):
                    raise ValueError("tool call arguments must decode to an object")
                args = parsed
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            return {
                "name": str(name),
                "args": args,
                "id": str(tool_call.get("id") or ""),
                "type": "tool_call",
            }

        raise ValueError("tool call requires name")

    @staticmethod
    def _coerce_ai_message_content(message: Any) -> str:
        content = attribute_access.optional(message, "content", "")
        if isinstance(content, str):
            return content
        if not content:
            return ""
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return ""

    @staticmethod
    def _validate_ollama_tool_choice(
        tool_choice: NativeToolChoice | None,
    ) -> None:
        if tool_choice is None:
            return
        if isinstance(tool_choice, NativeForcedFunctionChoice):
            return
        if isinstance(tool_choice, str) and tool_choice in {"auto", "required"}:
            return
        raise ValueError(
            "Ollama native tool calling supports only tool_choice=None, 'auto', 'required', or a forced function choice"
        )

    @staticmethod
    def _estimate_tool_output_text(content: str, tool_calls: tuple[LLMToolCall, ...]) -> str:
        parts = [content]
        for tool_call in tool_calls:
            parts.append(tool_call.name)
            parts.append(tool_call.arguments_json)
        return "".join(parts)

    def _to_lc_messages(self, messages: Sequence[ChatMessage]):
        """
        Convert internal ChatMessage list into LangChain message objects.
        """
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

        out = []
        for m in messages:
            if m.role == "system":
                out.append(SystemMessage(content=m.content))
            elif m.role == "user":
                out.append(HumanMessage(content=m.content))
            elif m.role == "assistant":
                if m.tool_calls:
                    lc_tool_calls = [self._internal_tool_call_to_langchain(tc) for tc in m.tool_calls]
                    out.append(AIMessage(content=m.content, tool_calls=lc_tool_calls))
                else:
                    out.append(AIMessage(content=m.content))
            elif m.role == "tool":
                if not m.tool_call_id or not str(m.tool_call_id).strip():
                    raise ValueError("tool message requires tool_call_id")
                out.append(ToolMessage(content=m.content, tool_call_id=str(m.tool_call_id)))
            else:
                out.append(SystemMessage(content=f"[{m.role.upper()}]\n{m.content}"))
        return out

    @staticmethod
    def _with_ollama_options(
        base_kwargs: dict[str, Any],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """
        Ollama (via langchain_ollama) expects generation parameters inside
        the `options` dictionary.

        Mapping:
            temperature -> options["temperature"]
            max_tokens  -> options["num_predict"]
        """
        kwargs = dict(base_kwargs or {})
        opts = dict(kwargs.get("options") or {})

        if temperature is not None:
            opts["temperature"] = temperature
        if max_tokens is not None:
            opts["num_predict"] = max_tokens

        kwargs["options"] = opts
        return kwargs

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        call = self.usage.begin_call(run_id=run_id, adapter=self)
        response: LLMAdapterResponse | None = None
        success = False
        err_type = None
        in_tok = 0
        out_tok = 0

        try:
            in_tok = int(self.estimate_tokens_for_messages(messages, model_hint=self.model_name_for_token_estimation))
            lc_msgs = self._to_lc_messages(messages)
            kwargs = self._with_ollama_options(self.defaults, temperature=temperature, max_tokens=max_tokens)
            res = self._execute(lambda: self._on_call_chat(lambda chat: chat.invoke(lc_msgs, **kwargs)))
            text = res.content or str(res)
            out_tok = int(self.estimate_tokens_for_text(text, model_hint=self.model_name_for_token_estimation))
            response = self._served_response(
                call,
                build_adapter_response(
                    content=text,
                    finish_reason=finish_reason_from_raw(langchain_done_reason(res)),
                    usage=LLMTokenUsage.from_counts(input_tokens=in_tok, output_tokens=out_tok),
                    model=self.model,
                    provider=self._provider_slug(),
                    provider_extensions=LLMProviderExtensions(usage_source="estimate"),
                ),
                _langchain_reported_model(res),
            )
            success = True
            return response

        except Exception as e:
            err_type = type(e).__name__
            raise

        finally:
            usage = response.usage if (success and response and response.usage) else LLMTokenUsage()
            self.usage.end_call(
                call,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                success=success,
                error_type=err_type,
            )

    def stream_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> Iterable[LLMStreamEvent]:
        call = self.usage.begin_call(run_id=run_id, adapter=self)
        success = False
        err_type = None
        in_tok = 0
        out_tok = 0

        try:
            in_tok = int(self.estimate_tokens_for_messages(messages, model_hint=self.model_name_for_token_estimation))
            lc_msgs = self._to_lc_messages(messages)
            kwargs = self._with_ollama_options(self.defaults, temperature=temperature, max_tokens=max_tokens)
            buf: list[str] = []
            signal = StreamFinishSignal()
            served_model: object = None

            try:
                for chunk in self._execute_streaming(
                    lambda: self._stream_on_call_chat(lambda chat: chat.stream(lc_msgs, **kwargs))
                ):
                    served_model = _langchain_reported_model(chunk) or served_model
                    signal.observe_finish(langchain_done_reason(chunk))
                    c = chunk.content
                    if c:
                        buf.append(c)
                        yield partial_stream_event(delta_content=c)

                out_tok = int(
                    self.estimate_tokens_for_text("".join(buf), model_hint=self.model_name_for_token_estimation)
                )
                success = True
                finish, refusal = signal.resolve()
                yield final_stream_event(
                    response=self._served_response(
                        call,
                        build_adapter_response(
                            content="".join(buf),
                            finish_reason=finish,
                            refusal=refusal,
                            usage=LLMTokenUsage.from_counts(input_tokens=in_tok, output_tokens=out_tok),
                            model=self.model,
                            provider=self._provider_slug(),
                            provider_extensions=LLMProviderExtensions(usage_source="estimate"),
                        ),
                        served_model,
                    )
                )
                return

            except (ExecutionProtectedWorkDeniedError, LLMQuotaExceeded):
                raise
            except Exception:
                if buf:
                    # Output was already emitted: re-issuing the call would duplicate it and hide the error.
                    raise
                if self.call_config.max_retries > 0:
                    # A retry budget is configured (A5-002): the stream path already used it (a retryable error
                    # up to max_retries + 1 attempts, a non-retryable one a single attempt). A buffered re-issue
                    # would run a second budget and exceed the cap, so it is not attempted. Fail closed.
                    raise
                res = self._execute(lambda: self._on_call_chat(lambda chat: chat.invoke(lc_msgs, **kwargs)))
                text = res.content or str(res)
                if text:
                    yield partial_stream_event(delta_content=text)
                out_tok = int(self.estimate_tokens_for_text(text, model_hint=self.model_name_for_token_estimation))
                success = True
                yield final_stream_event(
                    response=self._served_response(
                        call,
                        build_adapter_response(
                            content=text,
                            finish_reason=finish_reason_from_raw(langchain_done_reason(res)),
                            usage=LLMTokenUsage.from_counts(input_tokens=in_tok, output_tokens=out_tok),
                            model=self.model,
                            provider=self._provider_slug(),
                            provider_extensions=LLMProviderExtensions(usage_source="estimate"),
                        ),
                        _langchain_reported_model(res),
                    )
                )
                return

        except Exception as e:
            err_type = type(e).__name__
            raise

        finally:
            self.usage.end_call(
                call,
                input_tokens=in_tok,
                output_tokens=out_tok,
                success=success,
                error_type=err_type,
            )

    @property
    def model_capabilities(self) -> OllamaModelCapabilities:
        if self._model_capabilities is None:
            self._model_capabilities = self._capability_resolver.resolve(self.model)
        return self._model_capabilities

    def refresh_model_capabilities(self) -> OllamaModelCapabilities:
        self._model_capabilities = self._capability_resolver.resolve(self.model)
        return self._model_capabilities

    def supports_streaming(self) -> bool:
        return True

    def supports_call_timeout(self) -> bool:
        """Only an adapter-built ``ChatOllama`` can be rebuilt with the call timeout; an injected one cannot.

        ``ChatOllama`` builds its HTTP client at construction and takes no per-call timeout (EX-D3-01), so
        an adapter with an injected ``chat`` refuses a call that carries an effective timeout (fail closed).
        """
        return self._chat_factory is not None

    def _on_call_chat[R](self, call: Callable[[Any], R]) -> R:
        """Run ``call`` on the chat model of this attempt (built for the effective timeout when one is set)."""
        return call_on_client(
            shared=self.chat,
            derive=self._chat_factory,
            timeout=self._effective_call_timeout_sec(),
            call=call,
        )

    def _stream_on_call_chat[E](self, open_stream: Callable[[Any], Iterable[E]]) -> Iterable[E]:
        """Open a stream on the chat model of this attempt; a per-call client is closed when it ends."""
        return stream_on_client(
            shared=self.chat,
            derive=self._chat_factory,
            timeout=self._effective_call_timeout_sec(),
            open_stream=open_stream,
        )

    def supports_tools(self) -> bool:
        """Native non-streaming tool calling when the installed model declares tools."""
        return self.model_capabilities.supports_tools

    def supports_strict_tool_argument_conformance(self) -> bool:
        return self.supports_tools()

    def supports_structured_output(self) -> bool:
        return True

    def generate_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[CanonicalFunctionToolDefinition],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: NativeToolChoice | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        if not self.supports_tools():
            raise ValueError(f"Ollama model does not declare native tool support: {self.model}")
        self._validate_ollama_tool_choice(tool_choice)
        tool_definitions = resolve_canonical_tool_definitions(tools)
        provider_tools = wire_schemas_from_definitions(tool_definitions)
        call = self.usage.begin_call(run_id=run_id, adapter=self)
        response: LLMAdapterResponse | None = None
        success = False
        err_type = None
        in_tok = 0
        out_tok = 0

        try:
            in_tok = int(
                self.estimate_tokens_for_messages(
                    messages,
                    model_hint=self.model_name_for_token_estimation,
                )
            )
            lc_msgs = self._to_lc_messages(messages)
            kwargs = self._with_ollama_options(
                self.defaults,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            bind_kwargs: dict[str, Any] = {}
            projected_choice = project_ollama_native_tool_choice(tool_choice)
            if projected_choice is not None:
                bind_kwargs["tool_choice"] = projected_choice
            result = self._execute(
                lambda: self._on_call_chat(
                    lambda chat: chat.bind_tools(provider_tools, **bind_kwargs).invoke(lc_msgs, **kwargs)
                )
            )

            invalid_tool_calls = attribute_access.optional(result, "invalid_tool_calls", None) or []
            if invalid_tool_calls:
                raise ValueError("Ollama returned invalid native tool calls")

            tool_calls = tool_calls_from_langchain_message(result)
            if tool_calls:
                enforce_strict_tool_call_conformance(tool_calls, tool_definitions)
            content = self._coerce_ai_message_content(result)
            finish = finish_reason_from_raw(langchain_done_reason(result), has_tool_calls=bool(tool_calls))
            out_text = self._estimate_tool_output_text(content, tool_calls)
            out_tok = int(
                self.estimate_tokens_for_text(
                    out_text,
                    model_hint=self.model_name_for_token_estimation,
                )
            )
            response = self._served_response(
                call,
                build_adapter_response(
                    content=content,
                    finish_reason=finish,
                    usage=LLMTokenUsage.from_counts(input_tokens=in_tok, output_tokens=out_tok),
                    model=self.model,
                    provider=self._provider_slug(),
                    tool_calls=tool_calls,
                    provider_extensions=LLMProviderExtensions(usage_source="estimate"),
                ),
                _langchain_reported_model(result),
            )
            success = True
            return response

        except Exception as e:
            err_type = type(e).__name__
            raise

        finally:
            usage = response.usage if (success and response and response.usage) else LLMTokenUsage()
            self.usage.end_call(
                call,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                success=success,
                error_type=err_type,
            )

    @staticmethod
    def _coerce_parsed_structured_output(output_model: type[TStructured], parsed: Any) -> Any:
        if isinstance(parsed, output_model):
            return parsed
        if hasattr(output_model, "model_validate"):
            return output_model.model_validate(parsed)  # type: ignore[attr-defined]
        raise TypeError(f"Cannot validate structured output with {output_model}")

    @staticmethod
    def _structured_raw_text(raw: Any, validated: Any) -> str:
        content = attribute_access.optional(raw, "content", None)
        if isinstance(content, str) and content:
            return content
        if hasattr(validated, "model_dump_json"):
            return validated.model_dump_json()  # type: ignore[attr-defined]
        return str(validated)

    # --- Structured output via native Ollama JSON Schema ---
    def generate_structured(
        self,
        messages: Sequence[ChatMessage],
        output_model: type[TStructured],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMStructuredResult[TStructured]:
        call = self.usage.begin_call(run_id=run_id, adapter=self)
        response: LLMAdapterResponse | None = None
        success = False
        err_type = None
        in_tok = 0
        out_tok = 0

        try:
            in_tok = int(self.estimate_tokens_for_messages(messages, model_hint=self.model_name_for_token_estimation))
            lc_msgs = self._to_lc_messages(messages)

            generation_schema = prepare_ollama_generation_schema(output_model)
            structured_chat = self.chat.with_structured_output(
                generation_schema,
                method="json_schema",
                include_raw=True,
            )

            kwargs = self._with_ollama_options(self.defaults, temperature=temperature, max_tokens=max_tokens)
            result = structured_chat.invoke(lc_msgs, **kwargs)

            if not isinstance(result, dict):
                raise ValueError("Ollama structured output returned unexpected result type")

            parsing_error = result.get("parsing_error")
            if parsing_error is not None:
                raise parsing_error

            parsed = result.get("parsed")
            if parsed is None:
                raise ValueError("Ollama structured output returned no parsed result")

            validated = self._coerce_parsed_structured_output(output_model, parsed)
            txt = self._structured_raw_text(result.get("raw"), validated)
            out_tok = int(self.estimate_tokens_for_text(txt, model_hint=self.model_name_for_token_estimation))

            response = build_adapter_response(
                content=txt,
                usage=LLMTokenUsage.from_counts(input_tokens=in_tok, output_tokens=out_tok),
                model=self.model,
                provider=self._provider_slug(),
                provider_extensions=LLMProviderExtensions(usage_source="estimate"),
            )
            success = True
            return LLMStructuredResult(parsed=validated, response=response)

        except Exception as e:
            err_type = type(e).__name__
            raise

        finally:
            usage = response.usage if (success and response and response.usage) else LLMTokenUsage()
            self.usage.end_call(
                call,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                success=success,
                error_type=err_type,
            )


def _langchain_reported_model(message: object) -> object:
    """Model reported in a LangChain chat message's ``response_metadata`` (``model``), if any."""
    metadata = attribute_access.optional(message, "response_metadata", None)
    if isinstance(metadata, dict):
        return metadata.get("model")
    return None
