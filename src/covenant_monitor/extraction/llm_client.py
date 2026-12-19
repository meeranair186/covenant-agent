"""Provider-neutral LLM client with tool calling.

The agent loop speaks a small neutral message format; each provider adapter
converts it to the vendor API. Supported: Anthropic (default) and OpenAI.
``ScriptedLLM`` replays canned responses for tests and offline demos.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from covenant_monitor.config import Settings, get_settings


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


# Neutral history entries:
#   {"role": "user", "content": str}
#   {"role": "assistant", "text": str, "tool_calls": [ToolCall]}
#   {"role": "tool", "results": [(tool_call_id, content_str)]}
Message = dict[str, Any]


class LLMClient(ABC):
    name: str = "base"

    @abstractmethod
    def chat(self, system: str, history: list[Message], tools: list[ToolSpec]) -> LLMResponse: ...

    def complete(self, system: str, prompt: str) -> str:
        return self.chat(system, [{"role": "user", "content": prompt}], []).text


class AnthropicClient(LLMClient):
    name = "anthropic"

    def __init__(self, model: str, max_tokens: int = 2048):
        import anthropic

        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model = model
        self.max_tokens = max_tokens

    def _to_messages(self, history: list[Message]) -> list[dict]:
        out: list[dict] = []
        for m in history:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks: list[dict] = []
                if m.get("text"):
                    blocks.append({"type": "text", "text": m["text"]})
                for tc in m.get("tool_calls", []):
                    blocks.append(
                        {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                    )
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": tid, "content": content}
                            for tid, content in m["results"]
                        ],
                    }
                )
        return out

    def chat(self, system: str, history: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=self._to_messages(history),
        )
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        resp = self.client.messages.create(**kwargs)
        text_parts, calls = [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        return LLMResponse(
            text="".join(text_parts),
            tool_calls=calls,
            input_tokens=getattr(resp.usage, "input_tokens", 0),
            output_tokens=getattr(resp.usage, "output_tokens", 0),
        )


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, model: str):
        import openai

        self.client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model

    def _to_messages(self, system: str, history: list[Message]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in history:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("text") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m["tool_calls"]
                    ]
                out.append(msg)
            elif m["role"] == "tool":
                for tid, content in m["results"]:
                    out.append({"role": "tool", "tool_call_id": tid, "content": content})
        return out

    def chat(self, system: str, history: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        kwargs: dict[str, Any] = dict(model=self.model, messages=self._to_messages(system, history))
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=json.loads(tc.function.arguments))
            for tc in (msg.tool_calls or [])
        ]
        usage = resp.usage
        return LLMResponse(
            text=msg.content or "",
            tool_calls=calls,
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
        )


class ScriptedLLM(LLMClient):
    """Replays a fixed list of responses. Used in unit tests."""

    name = "scripted"

    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.calls: list[list[Message]] = []

    def chat(self, system: str, history: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        self.calls.append(list(history))
        if not self.responses:
            return LLMResponse(text="done")
        return self.responses.pop(0)


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    settings = settings or get_settings()
    if not settings.llm_available:
        raise RuntimeError(
            f"No API key found for provider '{settings.llm_provider}'. "
            "Set ANTHROPIC_API_KEY or OPENAI_API_KEY (see .env.example), "
            "or use the rule-based extractor."
        )
    if settings.llm_provider == "anthropic":
        return AnthropicClient(settings.anthropic_model)
    if settings.llm_provider == "openai":
        return OpenAIClient(settings.openai_model)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
