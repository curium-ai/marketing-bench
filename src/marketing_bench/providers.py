"""Model clients for the audit agent.

Every model is called through its maker's own API and SDK, behind the Responses interface the
agent speaks: OpenAI's Responses API for GPT models, xAI's and Meta's Responses APIs (which take
OpenAI's requests), Anthropic's Messages API and Google's GenAI SDK. Each runs at its provider's
default effort, caches the conversation so far, and carries the model's own reasoning (encrypted
reasoning, signed thinking, thought signatures) from one turn to the next. Model names without a
provider prefix (``gpt-6-sol``) or with ``openai/`` are OpenAI; any other prefix names the
provider (``anthropic/claude-opus-5-5``, ``gemini/gemini-3.8-flash``, ``xai/grok-4.7``,
``meta/muse-spark-1.3``).
"""

from __future__ import annotations

import json
import uuid
from functools import lru_cache
from types import SimpleNamespace

import anthropic
import httpx
import openai
import tiktoken
from google import genai
from google.genai import errors as genai_errors
from openai import APITimeoutError, OpenAI

from .config import get_api_key, get_provider_key

# Counts visible output tokens where a provider reports only a total.
TOKENS = tiktoken.get_encoding("o200k_base")

# The .env key each non-OpenAI provider reads.
PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "xai": "XAI_API_KEY",
    "meta": "META_API_KEY",
}


class SpendLimitError(RuntimeError):
    """A metered call the spend ledger refused; the run stops instead of carrying on."""


def transient(exc: BaseException) -> bool:
    """A provider fault a retry can clear: a timeout, a dropped connection, a rate limit or a
    server error. A rejected request, a refusal or spent credits are not."""
    if isinstance(
        exc, (openai.APIConnectionError, anthropic.APIConnectionError, httpx.TransportError)
    ):
        return True
    status = (
        exc.code if isinstance(exc, genai_errors.APIError) else getattr(exc, "status_code", None)
    )
    return isinstance(status, int) and (status in (408, 409, 429) or status >= 500)


def provider(model: str) -> str:
    return model.split("/", 1)[0] if "/" in model else "openai"


def is_openai(model: str) -> bool:
    return provider(model) == "openai"


def openai_model(model: str) -> str:
    return model.split("/", 1)[1] if model.startswith("openai/") else model


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [])


def _turns(items: list[dict]):
    """Responses input items grouped as the turns a chat-style API takes: one user message, one
    assistant turn (its reasoning, text and tool calls), or the tool results that answer it."""
    group, kind = [], None
    for item in items:
        role = item.get("role")
        if item.get("type") == "function_call_output":
            current = "tool"
        elif item.get("type") in ("reasoning", "function_call") or role == "assistant":
            current = "assistant"
        else:
            current = "user"
        if group and (current != kind or current == "user"):
            yield kind, group
            group = []
        group.append(item)
        kind = current
    if group:
        yield kind, group


def _function_call(call_id: str, name: str, arguments: dict, truncated: bool) -> dict:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments, ensure_ascii=False),
        # A call cut off by the token limit may carry partial arguments.
        "status": "incomplete" if truncated else "completed",
    }


def _response(
    identifier, model, truncated, output, input_tokens, cached, written, output_tokens, reasoning
):
    """A Responses-shaped result the agent reads. Input tokens include the cached ones."""
    return {
        "id": identifier,
        "model": model,
        "status": "incomplete" if truncated else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if truncated else None,
        "output": output,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
            "output_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


def _message(text: str) -> dict:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


# Constraints Anthropic's strict tools refuse; of array lengths, only a minItems of 0 or 1 is
# accepted. The agent still validates every tool call against the full schema, so a value outside
# them is rejected there, as it would be for any model.
ANTHROPIC_UNSUPPORTED = {
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
}


def _anthropic_schema(value):
    if isinstance(value, dict):
        return {
            key: _anthropic_schema(item)
            for key, item in value.items()
            if key not in ANTHROPIC_UNSUPPORTED and not (key == "minItems" and item > 1)
        }
    if isinstance(value, list):
        return [_anthropic_schema(item) for item in value]
    return value


class AnthropicResponses:
    """Claude through Anthropic's Messages API. Tools are strict, as OpenAI's are; every request
    caches the conversation so far; and each turn's content, signed thinking included, is replayed
    unchanged on the next."""

    base_url = "https://api.anthropic.com"

    def __init__(self, api_key: str):
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=0)
        self.responses = SimpleNamespace(create=self.create)

    def with_options(self, **kwargs):
        return self

    def create(self, **kwargs) -> dict:
        messages = []
        for kind, items in _turns(kwargs.get("input") or []):
            if kind == "assistant":
                native = next((i["content"] for i in items if i.get("type") == "reasoning"), None)
                messages.append({"role": "assistant", "content": native})
            elif kind == "tool":
                results = [
                    {"type": "tool_result", "tool_use_id": i["call_id"], "content": i["output"]}
                    for i in items
                ]
                messages.append({"role": "user", "content": results})
            else:
                text = {"type": "text", "text": _text(items[0].get("content"))}
                if messages and messages[-1]["role"] == "user":
                    # A note after tool results joins their turn, as Anthropic expects.
                    previous = messages[-1]["content"]
                    if isinstance(previous, str):
                        previous = [{"type": "text", "text": previous}]
                    messages[-1]["content"] = [*previous, text]
                else:
                    messages.append({"role": "user", "content": [text]})
        request = {
            "model": kwargs["model"].split("/", 1)[1],
            "max_tokens": kwargs["max_output_tokens"],
            "messages": messages,
            "cache_control": {"type": "ephemeral"},
            "timeout": kwargs.get("timeout"),
        }
        if kwargs.get("instructions"):
            request["system"] = kwargs["instructions"]
        if kwargs.get("tools"):
            request["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": _anthropic_schema(tool["parameters"]),
                    "strict": tool.get("strict", False),
                }
                for tool in kwargs["tools"]
            ]
            if kwargs.get("parallel_tool_calls") is False:
                request["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        try:
            # Streaming, because the SDK refuses a long non-streaming request.
            with self.client.messages.stream(**request) as stream:
                message = stream.get_final_message().model_dump(mode="json", exclude_none=True)
        except anthropic.APITimeoutError as exc:
            raise APITimeoutError(httpx.Request("POST", f"{self.base_url}/v1/messages")) from exc
        truncated = message["stop_reason"] == "max_tokens"
        # The whole turn rides in one reasoning item, so it is replayed exactly as returned.
        output = [{"type": "reasoning", "summary": [], "content": message["content"]}]
        for block in message["content"]:
            if block["type"] == "text" and block["text"]:
                output.append(_message(block["text"]))
            elif block["type"] == "tool_use":
                output.append(_function_call(block["id"], block["name"], block["input"], truncated))
        usage = message["usage"]
        # Anthropic counts thinking inside output_tokens; the rest is the visible text and tool
        # calls. Report the difference as reasoning, as other providers do.
        visible = sum(
            len(
                TOKENS.encode(
                    json.dumps(block.get("input"))
                    if block["type"] == "tool_use"
                    else block.get("text", ""),
                    disallowed_special=(),
                )
            )
            for block in message["content"]
            if block["type"] in ("text", "tool_use")
        )
        reasoning = max(0, usage["output_tokens"] - visible)
        cached = usage.get("cache_read_input_tokens") or 0
        written = usage.get("cache_creation_input_tokens") or 0
        return _response(
            message["id"],
            message["model"],
            truncated,
            output,
            usage["input_tokens"] + cached + written,
            cached,
            written,
            usage["output_tokens"],
            reasoning,
        )


class GeminiResponses:
    """Gemini through Google's GenAI SDK. Each turn's content, thought signatures included, is
    replayed unchanged on the next; Gemini caches a repeated prefix on its own."""

    base_url = "https://generativelanguage.googleapis.com"

    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.responses = SimpleNamespace(create=self.create)

    def with_options(self, **kwargs):
        return self

    def create(self, **kwargs) -> dict:
        contents, names = [], {}
        for kind, items in _turns(kwargs.get("input") or []):
            if kind == "assistant":
                for item in items:
                    if item.get("type") == "function_call":
                        names[item["call_id"]] = item["name"]
                native = next((i["content"] for i in items if i.get("type") == "reasoning"), None)
                contents.append(native)
            elif kind == "tool":
                parts = [
                    {
                        "function_response": {
                            "id": i["call_id"],
                            "name": names[i["call_id"]],
                            "response": {"output": i["output"]},
                        }
                    }
                    for i in items
                ]
                contents.append({"role": "user", "parts": parts})
            else:
                text = {"text": _text(items[0].get("content"))}
                if contents and contents[-1]["role"] == "user":
                    # A note after function responses joins their turn.
                    contents[-1] = {"role": "user", "parts": [*contents[-1]["parts"], text]}
                else:
                    contents.append({"role": "user", "parts": [text]})
        config = {
            "max_output_tokens": kwargs["max_output_tokens"],
            "automatic_function_calling": {"disable": True},
            # Otherwise the SDK resends on a CONTINUATION finish; the agent makes one call per turn.
            "automatic_continuation": False,
        }
        if kwargs.get("timeout"):
            config["http_options"] = {"timeout": int(kwargs["timeout"] * 1000)}
        if kwargs.get("instructions"):
            config["system_instruction"] = kwargs["instructions"]
        if kwargs.get("tools"):
            declarations = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters_json_schema": tool["parameters"],
                }
                for tool in kwargs["tools"]
            ]
            config["tools"] = [{"function_declarations": declarations}]
            # Gemini's equivalent of strict tools: calls adhere to the declared schema.
            config["tool_config"] = {"function_calling_config": {"mode": "VALIDATED"}}
        try:
            response = self.client.models.generate_content(
                model=kwargs["model"].split("/", 1)[1], contents=contents, config=config
            ).model_dump(mode="json", exclude_none=True)
        except httpx.TimeoutException as exc:
            raise APITimeoutError(httpx.Request("POST", self.base_url)) from exc
        candidate = (response.get("candidates") or [{}])[0]
        content = candidate.get("content") or {"role": "model", "parts": []}
        finish = candidate.get("finish_reason")
        # With automatic_continuation off, a CONTINUATION finish is a turn cut short, but its
        # function calls still arrive whole: only MAX_TOKENS can cut a call's arguments.
        truncated = finish in ("MAX_TOKENS", "CONTINUATION")
        output = [{"type": "reasoning", "summary": [], "content": content}]
        for n, part in enumerate(content.get("parts") or []):
            if part.get("text") and not part.get("thought"):
                output.append(_message(part["text"]))
            elif part.get("function_call"):
                call = part["function_call"]
                call_id = call.get("id") or f"{response.get('response_id')}-{n}"
                # The replayed call carries the same id its result answers.
                call["id"] = call_id
                output.append(
                    _function_call(
                        call_id, call["name"], call.get("args") or {}, finish == "MAX_TOKENS"
                    )
                )
        usage = response.get("usage_metadata") or {}
        reasoning = usage.get("thoughts_token_count") or 0
        return _response(
            response.get("response_id"),
            response.get("model_version"),
            truncated,
            output,
            usage.get("prompt_token_count") or 0,
            usage.get("cached_content_token_count") or 0,
            0,
            (usage.get("candidates_token_count") or 0) + reasoning,
            reasoning,
        )


# Providers whose own Responses API takes OpenAI's requests. Unlike their chat endpoints, it
# carries the model's encrypted reasoning from one turn to the next, as OpenAI's does for GPT.
RESPONSES_BASE_URLS = {"xai": "https://api.x.ai/v1", "meta": "https://api.meta.ai/v1"}


class CompatibleResponses:
    """A provider's own OpenAI-compatible Responses API, through the OpenAI SDK."""

    def __init__(self, name: str, api_key: str):
        self.client = OpenAI(base_url=RESPONSES_BASE_URLS[name], api_key=api_key, max_retries=0)
        self.base_url = self.client.base_url
        # Meta caches a prompt prefix only for requests routed together by a shared key, so every
        # request of one audit (one client) carries the same key.
        self.extra = {"prompt_cache_key": uuid.uuid4().hex} if name == "meta" else {}
        self.responses = SimpleNamespace(create=self.create)

    def with_options(self, **kwargs):
        return self

    def create(self, **kwargs):
        kwargs["model"] = kwargs["model"].split("/", 1)[1]
        return self.client.responses.create(**self.extra, **kwargs)


CLIENTS = {"anthropic": AnthropicResponses, "gemini": GeminiResponses}


def model_client(model: str):
    """The client the agent calls for `model`."""
    if is_openai(model):
        return OpenAI(api_key=get_api_key(), max_retries=0)
    name = provider(model)
    if name not in PROVIDER_KEYS:
        raise ValueError(f"No API key configured for provider {name!r} ({model})")
    key = get_provider_key(PROVIDER_KEYS[name])
    if name in RESPONSES_BASE_URLS:
        return CompatibleResponses(name, key)
    return CLIENTS[name](key)


@lru_cache(maxsize=1)
def provider_keys() -> frozenset[str]:
    """Every configured provider key, and the search key, for redaction. Read once."""
    keys = set()
    for name in (*PROVIDER_KEYS.values(), "PARALLEL_API_KEY"):
        try:
            keys.add(get_provider_key(name))
        except ValueError:
            pass
    return frozenset(keys)
