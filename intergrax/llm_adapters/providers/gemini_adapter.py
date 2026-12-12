# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from typing import Any

from google import genai
from google.genai import types

from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import (
    build_adapter_response,
    final_stream_event,
    partial_stream_event,
)
from intergrax.llm_adapters._shared.messages import split_system_messages
from intergrax.llm_adapters._shared.openai_tool_call_interop import tool_calls_from_openai_dicts
from intergrax.llm_adapters._shared.stream_finish_signal import (
    StreamFinishSignal,
    finish_reason_from_raw,
    gemini_stop_signal,
)
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.llm_provider import LLMProvider
from intergrax.llm_adapters.contracts.native_tool_choice import NativeToolChoice
from intergrax.llm_adapters.contracts.provider_extensions import LLMProviderExtensions
from intergrax.llm_adapters.contracts.stream_event import LLMStreamEvent
from intergrax.llm_adapters.contracts.structured_result import LLMStructuredResult, TStructured
from intergrax.llm_adapters.contracts.token_usage import LLMTokenUsage
from intergrax.llm_adapters.contracts.tool_call import LLMToolCall
from intergrax.llm_adapters.providers.gemini_tool_schema import openai_tools_to_gemini
from intergrax.llm_adapters.registry.context_window import (
    init_adapter_context_window_tokens,
    resolve_context_window_tokens,
)
from intergrax.utils import attribute_access


class GeminiChatAdapter(BaseLLMAdapter):
    """
    Gemini adapter based on the official Google Gen AI SDK (google-genai).

    - Uses genai.Client (official client type).
    - Supports:
        - generate_messages
        - stream_messages
    - Native tools via Gemini function calling.
    """

    # Conservative context window estimates (input + output).
    # Keep this small/safe unless you add a real token counter for Gemini.
    _GEMINI_CONTEXT_WINDOWS: dict[str, int] = {
        "gemini-2.5-pro": 1_000_000,
        "gemini-2.5-flash": 1_048_576,
        "gemini-2.0-pro": 1_000_000,
        "gemini-2.0-flash": 1_048_576,
    }

    DEFAULT_MODEL = "gemini-2.5-flash"
    ENV_API_KEY = "GOOGLE_API_KEY"

    def __init__(
        self,
        client: genai.Client | None = None,
        model: str | None = None,
        **defaults,
    ):
        super().__init__()
        self._apply_defaults_call_config(defaults)

        api_key = os.getenv(self.ENV_API_KEY)

        resolved_model = model or self.DEFAULT_MODEL

        if client is None:
            if not api_key:
                raise RuntimeError("GOOGLE_API_KEY not found in environment variables.")

            client = genai.Client(api_key=api_key)

        self.client: genai.Client = client
        self.model: str = resolved_model

        self.model_name_for_token_estimation = self.model
        self.defaults = defaults

        self._context_window_tokens: int = init_adapter_context_window_tokens(
            provider=LLMProvider.GEMINI,
            model=self.model,
            constructor_kwargs=defaults,
            legacy_windows=self._GEMINI_CONTEXT_WINDOWS,
        )

        self.provider = LLMProvider.GEMINI

    @property
    def context_window_tokens(self) -> int:
        """
        Cached maximum context window (input + output tokens) for the configured model.
        """
        return self._context_window_tokens

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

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

            system_text, convo = split_system_messages(messages)

            config = self._build_generation_config(
                system_text=system_text,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            if convo and convo[-1].role == "user":
                history = self._map_history(convo[:-1])
                prompt = convo[-1].content or ""

                chat_session = self.client.chats.create(
                    model=self.model,
                    history=history,
                    config=config,
                )
                api_response = self._execute(
                    lambda: chat_session.send_message(prompt, **self._gemini_call_config_kwargs(config))
                )
                text = api_response.text or ""
            else:
                contents = self._map_contents(convo)
                api_response = self._execute(
                    lambda: self.client.models.generate_content(
                        model=self.model,
                        contents=contents,
                        config=self._with_call_timeout(config),
                    )
                )
                text = api_response.text or ""

            out_tok = int(self.estimate_tokens_for_text(text, model_hint=self.model_name_for_token_estimation))
            response = self._served_response(
                call,
                build_adapter_response(
                    content=text,
                    finish_reason=finish_reason_from_raw(gemini_stop_signal(api_response)),
                    usage=LLMTokenUsage.from_counts(input_tokens=in_tok, output_tokens=out_tok),
                    model=self.model,
                    provider=self._provider_slug(),
                    provider_extensions=LLMProviderExtensions(usage_source="estimate"),
                ),
                attribute_access.optional(api_response, "model_version", None),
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
        buf: list[str] = []
        signal = StreamFinishSignal()
        served_model: object = None

        try:
            in_tok = int(self.estimate_tokens_for_messages(messages, model_hint=self.model_name_for_token_estimation))

            system_text, convo = split_system_messages(messages)

            config = self._build_generation_config(
                system_text=system_text,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            if convo and convo[-1].role == "user":
                history = self._map_history(convo[:-1])
                prompt = convo[-1].content or ""

                chat_session = self.client.chats.create(
                    model=self.model,
                    history=history,
                    config=config,
                )

                for chunk in self._execute_streaming(
                    lambda: chat_session.send_message_stream(prompt, **self._gemini_call_config_kwargs(config))
                ):
                    served_model = attribute_access.optional(chunk, "model_version", None) or served_model
                    signal.observe_finish(gemini_stop_signal(chunk))
                    txt = chunk.text
                    if txt:
                        buf.append(txt)
                        yield partial_stream_event(delta_content=txt)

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

            contents = self._map_contents(convo)
            stream_fn = attribute_access.optional(self.client.models, "generate_content_stream", None)
            if stream_fn is None:
                raise RuntimeError(
                    "GeminiChatAdapter.stream_messages fallback requires google-genai "
                    "Client.models.generate_content_stream, but it is not available in this SDK version."
                )

            for chunk in self._execute_streaming(
                lambda: stream_fn(
                    model=self.model,
                    contents=contents,
                    config=self._with_call_timeout(config),
                )
            ):
                served_model = attribute_access.optional(chunk, "model_version", None) or served_model
                signal.observe_finish(gemini_stop_signal(chunk))
                txt = attribute_access.optional(chunk, "text", None)
                if txt:
                    buf.append(txt)
                    yield partial_stream_event(delta_content=txt)

            out_tok = int(self.estimate_tokens_for_text("".join(buf), model_hint=self.model_name_for_token_estimation))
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

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _estimate_gemini_context_window(self, model: str) -> int:
        # Safe fallback (small) if unknown.
        return resolve_context_window_tokens(
            LLMProvider.GEMINI,
            model,
            legacy_windows=self._GEMINI_CONTEXT_WINDOWS,
        )

    def supports_streaming(self) -> bool:
        return True

    def supports_tool_streaming(self) -> bool:
        return True

    def supports_tools(self) -> bool:
        return True

    def supports_vision(self) -> bool:
        return True

    def supports_structured_output(self) -> bool:
        return True

    def generate_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools_schema: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: NativeToolChoice | None = None,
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
            system_text, convo = split_system_messages(messages)
            config = self._build_generation_config(
                system_text=system_text,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=openai_tools_to_gemini(tools_schema),
            )
            contents = self._map_contents(convo)
            api_response = self._execute(
                lambda: self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=self._with_call_timeout(config),
                )
            )
            text, tool_calls = self._parse_gemini_response(api_response)
            out_tok = int(self.estimate_tokens_for_text(text, model_hint=self.model_name_for_token_estimation))
            finish = finish_reason_from_raw(gemini_stop_signal(api_response), has_tool_calls=bool(tool_calls))
            response = self._served_response(
                call,
                build_adapter_response(
                    content=text,
                    finish_reason=finish,
                    usage=LLMTokenUsage.from_counts(input_tokens=in_tok, output_tokens=out_tok),
                    model=self.model,
                    provider=self._provider_slug(),
                    tool_calls=tool_calls,
                    provider_extensions=LLMProviderExtensions(usage_source="estimate"),
                ),
                attribute_access.optional(api_response, "model_version", None),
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

    def stream_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools_schema: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: NativeToolChoice | None = None,
        run_id: str | None = None,
    ) -> Iterable[LLMStreamEvent]:
        call = self.usage.begin_call(run_id=run_id, adapter=self)
        success = False
        err_type = None
        in_tok = 0
        out_tok = 0
        buf: list[str] = []
        signal = StreamFinishSignal()

        try:
            in_tok = int(self.estimate_tokens_for_messages(messages, model_hint=self.model_name_for_token_estimation))
            system_text, convo = split_system_messages(messages)
            config = self._build_generation_config(
                system_text=system_text,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=openai_tools_to_gemini(tools_schema),
            )
            contents = self._map_contents(convo)
            stream_fn = attribute_access.optional(self.client.models, "generate_content_stream", None)
            if stream_fn is None:
                result = self.generate_with_tools(
                    messages,
                    tools_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tool_choice=tool_choice,
                    run_id=run_id,
                )
                yield final_stream_event(response=result)
                return

            tool_calls_acc: tuple[LLMToolCall, ...] = ()
            served_model: object = None
            for chunk in self._execute_streaming(
                lambda: stream_fn(model=self.model, contents=contents, config=self._with_call_timeout(config))
            ):
                served_model = attribute_access.optional(chunk, "model_version", None) or served_model
                txt = attribute_access.optional(chunk, "text", None)
                if txt:
                    buf.append(txt)
                    yield partial_stream_event(delta_content=txt)
                signal.observe_finish(gemini_stop_signal(chunk))
                _, chunk_tools = self._parse_gemini_response(chunk)
                if chunk_tools:
                    tool_calls_acc = chunk_tools

            out_tok = int(self.estimate_tokens_for_text("".join(buf), model_hint=self.model_name_for_token_estimation))
            finish, refusal = signal.resolve(has_tool_calls=bool(tool_calls_acc))
            success = True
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
                        tool_calls=tool_calls_acc,
                        provider_extensions=LLMProviderExtensions(usage_source="estimate"),
                    ),
                    served_model,
                )
            )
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

    def generate_structured(
        self,
        messages: Sequence[ChatMessage],
        output_model: type[TStructured],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMStructuredResult[TStructured]:
        schema = self._model_json_schema(output_model)
        schema_msg = ChatMessage(
            role="user",
            content=(
                "Return ONLY a single JSON object matching this JSON Schema:\n" + json.dumps(schema, ensure_ascii=False)
            ),
        )
        adapter_response = self.generate_messages(
            list(messages) + [schema_msg],
            temperature=temperature,
            max_tokens=max_tokens,
            run_id=run_id,
        )
        raw = adapter_response.content
        json_str = self._extract_json_object(raw) or raw.strip()
        parsed = self._validate_with_model(output_model, json_str)
        return LLMStructuredResult(parsed=parsed, response=adapter_response)

    def _parse_gemini_response(self, response: Any) -> tuple[str, tuple[LLMToolCall, ...]]:
        text_parts: list[str] = []
        tool_calls_raw: list[dict[str, Any]] = []
        candidates = attribute_access.optional(response, "candidates", None) or []
        for cand in candidates:
            content = attribute_access.optional(cand, "content", None)
            if content is None:
                continue
            for part in attribute_access.optional(content, "parts", None) or []:
                if attribute_access.optional(part, "text", None):
                    text_parts.append(part.text or "")
                fc = attribute_access.optional(part, "function_call", None)
                if fc is not None:
                    name = attribute_access.optional(fc, "name", "") or ""
                    args = attribute_access.optional(fc, "args", None) or {}
                    tool_calls_raw.append(
                        {
                            "id": name or "gemini_call",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    )
        return "".join(text_parts), tool_calls_from_openai_dicts(tool_calls_raw)

    def _with_call_timeout(self, config: types.GenerateContentConfig) -> types.GenerateContentConfig:
        """``config`` with ``http_options.timeout`` (milliseconds) set to the effective call timeout (EX-D3-01)."""
        timeout = self._effective_call_timeout_sec()
        if timeout is None:
            return config
        millis = max(1, round(timeout * 1000.0))
        return config.model_copy(update={"http_options": types.HttpOptions(timeout=millis)})

    def _gemini_call_config_kwargs(self, config: types.GenerateContentConfig) -> dict[str, Any]:
        """``{"config": ...}`` for a chat ``send_message`` call that carries the timeout, or nothing."""
        if self._effective_call_timeout_sec() is None:
            return {}
        return {"config": self._with_call_timeout(config)}

    def _build_generation_config(
        self,
        *,
        system_text: str,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[Any] | None = None,
    ) -> types.GenerateContentConfig:
        # Merge defaults (adapter-level) with call-level overrides.
        # Keep it explicit: only pass supported fields.
        temp = temperature if temperature is not None else self.defaults.get("temperature", None)
        out_tokens = max_tokens if max_tokens is not None else self.defaults.get("max_tokens", None)

        kwargs = {}

        if system_text:
            kwargs["system_instruction"] = system_text
        if temp is not None:
            kwargs["temperature"] = float(temp)
        if out_tokens is not None:
            kwargs["max_output_tokens"] = int(out_tokens)
        if tools:
            kwargs["tools"] = tools

        return types.GenerateContentConfig(**kwargs)

    def _map_history(self, msgs: Sequence[ChatMessage]) -> list[types.Content]:
        """
        Map prior messages (excluding the last user prompt) into chat history.
        Uses official typed Content classes.
        """
        out: list[types.Content] = []
        for m in msgs:
            if not m.content:
                continue
            out.append(self._to_content(m))
        return out

    def _map_contents(self, msgs: Sequence[ChatMessage]) -> list[types.Content]:
        """
        Map full conversation into contents list (for generate_content fallback).
        """
        out: list[types.Content] = []
        for m in msgs:
            if not m.content:
                continue
            out.append(self._to_content(m))
        return out

    def _to_content(self, m: ChatMessage) -> types.Content:
        """ChatMessage -> google.genai Content (user/model roles, tool results)."""
        if m.role == "tool":
            fr = types.Part.from_function_response(
                name=m.name or "tool",
                response={"output": m.content or ""},
            )
            return types.UserContent(parts=[fr])

        if m.role == "assistant" and m.tool_calls:
            parts: list[Any] = []
            if m.content:
                parts.append(types.Part(text=m.content))
            for tc in m.tool_calls:
                fn = tc.get("function") or {}
                args_raw = fn.get("arguments") or "{}"
                try:
                    args_obj = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                except json.JSONDecodeError:
                    args_obj = {}
                parts.append(
                    types.Part.from_function_call(
                        name=fn.get("name") or "",
                        args=args_obj if isinstance(args_obj, dict) else {},
                    )
                )
            return types.ModelContent(parts=parts)

        part = types.Part(text=m.content or "")
        if m.role == "user":
            return types.UserContent(parts=[part])
        return types.ModelContent(parts=[part])
