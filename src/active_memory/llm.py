"""OpenRouter LLM client and TypeSafe Jev usage/cost tracker."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

# USD per 1M tokens (OpenRouter Dec 2026; Jev estimated at ~1/3 gpt-6-luna input cost)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "openai/gpt-6-luna": (0.10, 0.50),
    "openai/gpt-6-luna-pro": (0.10, 0.50),
    "openai/gpt-6.1-terra": (1.00, 5.00),
    "openai/gpt-6.1-sol": (2.00, 10.00),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "anthropic/claude-sonnet-5.5": (3.00, 10.00),
    "deepseek/deepseek-v4.1-flash": (0.05, 0.48),
    "jev-latest": (0.03, 0.03),
}


@dataclass
class UsageTracker:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_cost_usd: float = 0.0
    jev_calls: int = 0
    jev_prompt_tokens: int = 0
    jev_completion_tokens: int = 0
    jev_cost_usd: float = 0.0
    compaction_calls: int = 0
    compaction_prompt_tokens: int = 0
    compaction_completion_tokens: int = 0
    compaction_cost_usd: float = 0.0

    @property
    def total_input_tokens(self) -> int:
        return self.prompt_tokens + self.compaction_prompt_tokens

    @property
    def total_input_tokens_with_jev(self) -> int:
        return self.prompt_tokens + self.compaction_prompt_tokens + self.jev_prompt_tokens

    @property
    def total_cost_usd(self) -> float:
        return self.llm_cost_usd + self.compaction_cost_usd + self.jev_cost_usd

    def add_llm(self, model: str, prompt_tokens: int, completion_tokens: int, *, is_compaction: bool = False) -> None:
        p_in, p_out = MODEL_PRICING.get(model, (0.10, 0.50))
        cost = (prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000.0
        if is_compaction:
            self.compaction_calls += 1
            self.compaction_prompt_tokens += prompt_tokens
            self.compaction_completion_tokens += completion_tokens
            self.compaction_cost_usd += cost
        else:
            self.llm_calls += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.llm_cost_usd += cost

    def add_jev(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.jev_calls += 1
        self.jev_prompt_tokens += prompt_tokens
        self.jev_completion_tokens += completion_tokens
        p_in, p_out = MODEL_PRICING["jev-latest"]
        self.jev_cost_usd += (prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000.0

    def merge(self, other: "UsageTracker") -> None:
        self.llm_calls += other.llm_calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.llm_cost_usd += other.llm_cost_usd
        self.jev_calls += other.jev_calls
        self.jev_prompt_tokens += other.jev_prompt_tokens
        self.jev_completion_tokens += other.jev_completion_tokens
        self.jev_cost_usd += other.jev_cost_usd
        self.compaction_calls += other.compaction_calls
        self.compaction_prompt_tokens += other.compaction_prompt_tokens
        self.compaction_completion_tokens += other.compaction_completion_tokens
        self.compaction_cost_usd += other.compaction_cost_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "llm_cost_usd": round(self.llm_cost_usd, 6),
            "compaction_calls": self.compaction_calls,
            "compaction_prompt_tokens": self.compaction_prompt_tokens,
            "compaction_completion_tokens": self.compaction_completion_tokens,
            "compaction_cost_usd": round(self.compaction_cost_usd, 6),
            "jev_calls": self.jev_calls,
            "jev_prompt_tokens": self.jev_prompt_tokens,
            "jev_completion_tokens": self.jev_completion_tokens,
            "jev_cost_usd": round(self.jev_cost_usd, 6),
            "total_input_tokens": self.total_input_tokens,
            "total_input_tokens_with_jev": self.total_input_tokens_with_jev,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }


def make_openrouter_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key, timeout=90.0)


def chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    tracker: UsageTracker | None = None,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    is_compaction: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    resp: Any = None
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(**kwargs)
            if getattr(resp, "choices", None):
                break
            last_err = RuntimeError(f"Empty choices in completion response (attempt {attempt + 1})")
        except Exception as e:
            last_err = e
        if attempt < 3:
            time.sleep(min(8.0, 1.5 * (2 ** attempt)))
    if resp is None or not getattr(resp, "choices", None):
        raise last_err or RuntimeError("Completion failed with empty choices")
    if tracker is not None and resp.usage is not None:
        tracker.add_llm(
            model,
            getattr(resp.usage, "prompt_tokens", 0) or 0,
            getattr(resp.usage, "completion_tokens", 0) or 0,
            is_compaction=is_compaction,
        )
    return resp
